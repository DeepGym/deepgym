"""Host-side provider loops: credentials never enter the desktop sandbox.

USD enforcement uses returned usage and caller-supplied prices, so one response
can overshoot the cap. SDK retries are disabled and request timeouts use remaining
wall time. Session propagates remaining deadlines through actions and screenshots;
SDK transport timeouts do not guarantee an absolute response deadline. These agents
do not score, close, or acknowledge provider safety checks automatically.

Every model message goes to ``AgentResult.messages``: the system prompt, the task, each
full response (with its reasoning, text and actions, and its usage) and what was sent
back. Under a TracedSession, the first action of each reply also carries the messages
since the last step and the reply's usage (see :class:`.episode.Episode`). A screenshot
sent to the model is left out of the messages: it is the observation of the step before.
"""

from __future__ import annotations

from typing import Any

from deepgym.agents.actions import anthropic_actions, openai_actions
from deepgym.agents.base import (
    AgentResult,
    Budget,
    BudgetExceeded,
    Cost,
    TokenPrices,
)
from deepgym.agents.episode import Episode
from deepgym.agents.kept_responses import InputCount
from deepgym.agents.providers import (
    ANTHROPIC_MAX_TOKENS,
    OWN_STOPS,
    SDK_RETRIES,
    AnthropicEffort,
    NoResponseError,
    OpenAIEffort,
    OpenAIMaximum,
    account,
    anthropic_client,
    anthropic_ended,
    anthropic_incomplete,
    anthropic_message,
    anthropic_stop,
    anthropic_thinking,
    api_error,
    check_parts,
    openai_failed,
    openai_incomplete,
    openai_message,
    unresolved_usage,
    validate_budget,
)
from deepgym.exceptions import ActionError, DeepGymError
from deepgym.models import Action, Observation
from deepgym.session import Session

_SYSTEM = (
    'Operate the desktop using screenshots and computer actions to complete the user task. '
    'When finished, stop calling tools and explain the result. If unable to finish, say so.'
)


def _image(screenshot: str | None) -> str:
    if not screenshot:
        raise ValueError('Computer agents require a desktop observation with a screenshot')
    return screenshot


class AnthropicComputerAgent:
    """Drive Session with Anthropic's computer toolset; import the SDK only on run.

    Args:
        model: Provider model supporting computer_toolset_20260801.
        prices: Explicit model-specific rates, required for a USD budget.
        effort: Effort level, sent with adaptive thinking; None sends neither.
        max_tokens: Output limit per response; defaults to Opus 5.5's maximum so the
            harness never caps the model below what it can produce.
        thinking_tokens: Takes the place of adaptive thinking for a model without it, such as
            Claude Haiku 4.5: it may think for so many tokens, from 1,024 to *max_tokens* - 1.
    """

    def __init__(
        self,
        model: str,
        prices: TokenPrices | None = None,
        effort: AnthropicEffort | None = 'max',
        max_tokens: int = ANTHROPIC_MAX_TOKENS,
        thinking_tokens: int | None = None,
    ) -> None:
        self.model = model
        self.prices = prices
        self.effort = effort
        self.max_tokens = max_tokens
        self.thinking_tokens = thinking_tokens

    def run(
        self, session: Session, initial: Observation, *, task: str, budget: Budget
    ) -> AgentResult:
        """Run the task and return its trajectory without grading.

        Raises:
            ImportError: If the optional anthropic extra is absent.
            ValueError: If required prices or the initial screenshot are missing.
        """
        validate_budget(budget, self.prices)
        screenshot = _image(initial.screenshot)
        import anthropic

        episode = Episode(session, budget, _SYSTEM, task)
        tracker = episode.tracker
        messages: list[dict[str, Any]] = [
            {
                'role': 'user',
                'content': [
                    {'type': 'text', 'text': task},
                    {
                        'type': 'image',
                        'source': {'type': 'base64', 'media_type': 'image/png', 'data': screenshot},
                    },
                ],
            }
        ]
        client = anthropic_client(max_retries=SDK_RETRIES)
        try:
            while True:
                if session.done:
                    return episode.result('session_done')
                tracker.before_turn()
                # Cache the growing prefix: without it every turn re-bills all earlier
                # screenshots.
                response = anthropic_message(
                    client,
                    tracker,
                    self.prices,
                    model=self.model,
                    max_tokens=self.max_tokens,
                    cache_control={'type': 'ephemeral'},
                    **anthropic_thinking(self.effort, self.thinking_tokens),
                    system=_SYSTEM,
                    tools=[
                        {
                            'type': 'computer_toolset_20260801',
                            'configs': {'zoom': {'enabled': False}},
                        }
                    ],
                    messages=messages,
                    timeout=tracker.request_timeout,
                )
                tracker.served_models.append(response.get('model'))
                episode.say('assistant', response)
                if incomplete := anthropic_incomplete(response):
                    reason, error = incomplete
                    return episode.result(reason, error=error)
                episode.answered = True
                account(tracker, response.get('usage'), self.prices, 'anthropic')
                if tracker.cut_at_output_limit(response.get('stop_reason')):
                    return episode.result('output_limit', error='Provider cut off this response')
                content = response['content']
                messages.append({'role': 'assistant', 'content': content})
                text = ' '.join(part['text'] for part in content if part['type'] == 'text')
                if ended := anthropic_ended(response):
                    reason, error = ended
                    return episode.result(reason, text, error=error)
                calls = [part for part in content if part['type'] == 'tool_use']
                if not calls:
                    if anthropic_stop(response.get('stop_reason')) == 'completed':
                        return episode.result('completed', text)
                    note = 'Continue from the output limit.'
                    messages.append({'role': 'user', 'content': note})
                    episode.say('user', note)
                    continue
                results = []
                observation: Observation | None = None
                failed = False
                for call in calls:
                    result: dict[str, Any] = {
                        'type': 'tool_result',
                        'tool_use_id': call['id'],
                        'toolset_name': call.get('toolset_name') or 'computer',
                        'content': 'OK',
                    }
                    try:
                        if failed:
                            raise ValueError('Not executed: an earlier action in this batch failed')
                        for action in anthropic_actions(call['name'], call.get('input') or {}):
                            observation = episode.act(action)
                    except (ValueError, ActionError) as exc:
                        failed = True
                        result.update(is_error=True, content=f'Action rejected: {exc}')
                    results.append(result)
                if not session.done and (observation is None or not observation.screenshot):
                    observation = episode.act(Action(action_type='screenshot'))
                # Said after every action of this reply, so they go with the next reply's
                # step, and before the screenshot joins one: it is the last step's observation.
                for result in results:
                    episode.say('tool', result)
                if session.done:
                    return episode.result('session_done')
                image = {
                    'type': 'image',
                    'source': {
                        'type': 'base64',
                        'media_type': 'image/png',
                        'data': _image(observation.screenshot),
                    },
                }
                # The API accepts only text in an error result, so the screenshot goes on the
                # last successful result, or after the results when every action failed.
                ok = [result for result in results if not result.get('is_error')]
                if ok:
                    ok[-1]['content'] = [{'type': 'text', 'text': ok[-1]['content']}, image]
                    messages.append({'role': 'user', 'content': results})
                else:
                    messages.append({'role': 'user', 'content': [*results, image]})
        except BudgetExceeded as exc:
            return episode.result(exc.reason)
        except DeepGymError as exc:
            reason = tracker.failure(exc)
            return episode.result(reason, error=f'Session step failed: {type(exc).__name__}')
        except anthropic.APIError as exc:
            tracker.add_usage(None, Cost(provenance='Anthropic failed request; billing unknown'))
            reason = tracker.failure(exc)
            return episode.result(reason, error=f'Anthropic {api_error(exc)}')
        except (ValueError, KeyError, TypeError) as exc:
            return episode.result('error', error=f'Invalid Anthropic response: {exc}')
        finally:
            client.close()
            episode.record_unattached()


class OpenAIComputerAgent:
    """Drive Session with the OpenAI Responses computer tool, importing the SDK lazily.

    Args:
        model: Provider model supporting the Responses computer tool.
        prices: Explicit model-specific rates, required for a USD budget.
        effort: Reasoning effort; None sends no reasoning setting. No output limit is sent,
            so the model may use its full output allowance.
        reasoning_summary: Ask for a summary of the model's reasoning, which the trace then
            holds in each response. Off by default: OpenAI refuses it to an organization
            it has not verified, and such a run ends as ``setup_error``, with no verdict.
    """

    def __init__(
        self,
        model: str,
        prices: TokenPrices | None = None,
        effort: OpenAIEffort | OpenAIMaximum | None = 'max',
        reasoning_summary: bool = False,
    ) -> None:
        self.model = model
        self.prices = prices
        self.effort = effort
        self.reasoning_summary = reasoning_summary

    def run(
        self, session: Session, initial: Observation, *, task: str, budget: Budget
    ) -> AgentResult:
        """Run the task, stopping before any call with pending safety checks.

        Raises:
            ImportError: If the optional openai extra is absent.
            ValueError: If required prices or the initial screenshot are missing.
        """
        validate_budget(budget, self.prices)
        screenshot = _image(initial.screenshot)
        import openai

        episode = Episode(session, budget, _SYSTEM, task)
        tracker = episode.tracker
        items: list[dict[str, Any]] = [
            {
                'role': 'user',
                'content': [
                    {'type': 'input_text', 'text': task},
                    {'type': 'input_image', 'image_url': f'data:image/png;base64,{screenshot}'},
                ],
            }
        ]
        previous: str | None = None
        count = InputCount(self.model)
        client = openai.OpenAI(max_retries=SDK_RETRIES)
        try:
            while True:
                if session.done:
                    return episode.result('session_done')
                tracker.before_turn()
                response = openai_message(
                    client,
                    self.effort,
                    summary=self.reasoning_summary,
                    model=self.model,
                    instructions=_SYSTEM,
                    tools=[{'type': 'computer'}],
                    input=items,
                    previous_response_id=previous,
                    timeout=tracker.request_timeout,
                )
                tracker.served_models.append(response.get('model'))
                episode.say('assistant', response)
                check_parts(response)
                incomplete = openai_incomplete(response, answered=episode.answered)
                if incomplete and incomplete[0] not in OWN_STOPS:
                    # The provider's failure or block whatever else the response holds, which
                    # may be no usage at all: classified before accounting can fail on that.
                    unresolved_usage(tracker, response.get('usage'), 'openai')
                    return episode.result(incomplete[0], error=incomplete[1])
                episode.answered = True
                account(tracker, response.get('usage'), self.prices, 'openai')
                count.compare(response)
                if tracker.cut_at_output_limit(
                    (response.get('incomplete_details') or {}).get('reason')
                ):
                    return episode.result('output_limit', error='Provider cut off this response')
                previous, output = response['id'], response['output']
                parts = [
                    part
                    for item in output
                    if item['type'] == 'message'
                    for part in item.get('content', [])
                ]
                refusal = ' '.join(part['refusal'] for part in parts if part['type'] == 'refusal')
                if refusal:
                    return episode.result('refusal', refusal)
                text = ' '.join(  # a gateway can send a null for none
                    part.get('text', '') for part in parts if part['type'] == 'output_text'
                )
                calls = [item for item in output if item['type'] == 'computer_call']
                if any(call.get('pending_safety_checks') for call in calls):
                    return episode.result(
                        'safety_check',
                        error=('Provider safety checks require approval; no actions executed'),
                    )
                if incomplete:
                    reason, error = incomplete
                    return episode.result(reason, error=error)
                if not calls:
                    return episode.result('completed', text)
                items = []
                notes = []
                for call in calls:
                    actions = call.get('actions') or (
                        [call['action']] if call.get('action') else []
                    )
                    if not actions:
                        raise ValueError('computer_call contains no actions')
                    observation: Observation | None = None
                    try:
                        for data in actions:
                            for action in openai_actions(data):
                                observation = episode.act(action)
                    except (ValueError, ActionError) as exc:
                        notes.append(
                            f'Action rejected: {exc}. Remaining actions in this call skipped.'
                        )
                    if session.done:
                        break
                    if observation is None or not observation.screenshot:
                        observation = episode.act(Action(action_type='screenshot'))
                    screenshot = _image(observation.screenshot)
                    items.append(
                        {
                            'type': 'computer_call_output',
                            'call_id': call['call_id'],
                            'output': {
                                'type': 'computer_screenshot',
                                'image_url': f'data:image/png;base64,{screenshot}',
                            },
                        }
                    )
                # Said after every action of this reply, so they go with the next reply's
                # step, without the screenshot: it is the last step's observation.
                for item in items:
                    episode.say('tool', {**item, 'output': {'type': 'computer_screenshot'}})
                if notes:
                    note = ' '.join(notes)
                    items.append({'role': 'user', 'content': note})
                    episode.say('user', note)
                if session.done:
                    return episode.result('session_done')
        except BudgetExceeded as exc:
            return episode.result(exc.reason)
        except DeepGymError as exc:
            reason = tracker.failure(exc)
            return episode.result(reason, error=f'Session step failed: {type(exc).__name__}')
        except (openai.APIError, NoResponseError) as exc:
            tracker.add_usage(None, Cost(provenance='OpenAI failed request; billing unknown'))
            reason, error = openai_failed(
                exc, tracker, summary=self.reasoning_summary, answered=episode.answered
            )
            return episode.result(reason, error=error)
        except (ValueError, KeyError, TypeError) as exc:
            return episode.result('error', error=f'Invalid OpenAI response: {exc}')
        finally:
            client.close()
            episode.record_unattached()
