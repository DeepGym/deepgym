"""Host-side provider loops that act only through the tools that an environment gives.

The model gets the environment's declared API tools (HTTP calls to the app under test, sent
from inside the sandbox's offline namespace; see :mod:`deepgym.tools`) or, where it declares
none, its shell, and a ``done`` tool (see :mod:`deepgym.agents.tool_episode`), nothing
else: no hosted or server-side tool (web search, code execution, browsing) is ever
requested, so the model cannot read a live public copy of the data it is graded on.
Provider keys stay in this process; the sandbox only ever sees what the model does in it.

Each tool call is one Session action. The model gets its observation back whole: of an API
tool the runner's record of the call, with the full request, the full response (status,
headers, body), timing, and whether a write whose response was lost may have happened.
A call is never retried. Only the done tool ends an episode; a reply without tool calls
gets a reminder instead. Streaming, accounting and incomplete-response handling are the
computer agents' (see :mod:`deepgym.agents.providers`). Every model message goes to
``AgentResult.messages``, a response that never completed too (what arrived of it, marked
``status: incomplete``; its tool calls never run); under a TracedSession, each step also
carries the messages that produced it and their usage (see :func:`.base.apply_action`).
"""

from __future__ import annotations

from typing import Any

from deepgym.agents.base import (
    AgentResult,
    Budget,
    BudgetExceeded,
    Cost,
    TokenPrices,
)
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
from deepgym.agents.tool_episode import ToolEpisode, tool_specs
from deepgym.exceptions import DeepGymError
from deepgym.json_reading import read_json
from deepgym.models import Observation
from deepgym.session import Session

_NO_CALL = 'No tool was called. Continue with the tools, or call done when the task is finished.'


class AnthropicToolAgent:
    """Drive Session through its API tools, or its shell, with Anthropic; import the SDK on run.

    Args:
        model: Provider model with client tool use.
        prices: Explicit model-specific rates, required for a USD budget.
        effort: Adaptive-thinking effort; None sends no thinking or effort settings.
        max_tokens: Output limit per response; defaults to Opus 5.5's maximum so the
            harness never caps the model below what it can produce.
    """

    def __init__(
        self,
        model: str,
        prices: TokenPrices | None = None,
        effort: AnthropicEffort | None = 'max',
        max_tokens: int = ANTHROPIC_MAX_TOKENS,
    ) -> None:
        self.model = model
        self.prices = prices
        self.effort = effort
        self.max_tokens = max_tokens

    def run(
        self, session: Session, initial: Observation, *, task: str, budget: Budget
    ) -> AgentResult:
        """Run the task until the model calls done, and return its trajectory without grading.

        Raises:
            ImportError: If the optional anthropic extra is absent.
            ValueError: If required prices are missing or the environment gives a model no tool.
        """
        validate_budget(budget, self.prices)
        tools = [
            {'name': name, 'description': description, 'input_schema': schema}
            for name, description, schema in tool_specs(session.environment)
        ]
        import anthropic

        episode = ToolEpisode(session, budget, task, initial)
        tracker = episode.tracker
        messages: list[dict[str, Any]] = [{'role': 'user', 'content': episode.prompt}]
        client = anthropic_client(max_retries=SDK_RETRIES)
        try:
            while True:
                if session.done:
                    return episode.result('session_done')
                tracker.before_turn()
                response = anthropic_message(
                    client,
                    tracker,
                    self.prices,
                    model=self.model,
                    max_tokens=self.max_tokens,
                    cache_control={'type': 'ephemeral'},
                    **anthropic_thinking(self.effort),
                    system=episode.system,
                    tools=tools,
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
                    finished = anthropic_stop(response.get('stop_reason')) == 'completed'
                    note = _NO_CALL if finished else 'Continue from the output limit.'
                    messages.append({'role': 'user', 'content': note})
                    episode.remind(text, note)
                    continue
                outcomes = episode.execute([(call['name'], call.get('input')) for call in calls])
                if outcomes is None:
                    return episode.result('completed', episode.answers(text))
                results = [
                    {
                        'type': 'tool_result',
                        'tool_use_id': call['id'],
                        'content': output,
                        **({'is_error': True} if failed else {}),
                    }
                    for call, (output, failed) in zip(calls, outcomes)
                ]
                for result in results:
                    episode.say('tool', result)
                messages.append({'role': 'user', 'content': results})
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


def _arguments(text: str) -> object:
    """A function call's arguments, or its raw text when that isn't JSON (then rejected)."""
    try:
        return read_json(text)
    except ValueError:
        return text


class OpenAIToolAgent:
    """Drive Session through its API tools, or its shell, with OpenAI Responses function calls.

    Args:
        model: Provider model with function calling.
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
        """Run the task until the model calls done, and return its trajectory without grading.

        Raises:
            ImportError: If the optional openai extra is absent.
            ValueError: If required prices are missing or the environment gives a model no tool.
        """
        validate_budget(budget, self.prices)
        tools = [
            {
                'type': 'function',
                'name': name,
                'description': description,
                'parameters': schema,
                'strict': False,  # strict mode can't express a free-form JSON body
            }
            for name, description, schema in tool_specs(session.environment)
        ]
        import openai

        episode = ToolEpisode(session, budget, task, initial)
        tracker = episode.tracker
        items: list[dict[str, Any]] = [
            {'role': 'user', 'content': [{'type': 'input_text', 'text': episode.prompt}]}
        ]
        previous: str | None = None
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
                    instructions=episode.system,
                    tools=tools,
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
                text = ' '.join(part['text'] for part in parts if part['type'] == 'output_text')
                if incomplete:
                    reason, error = incomplete
                    return episode.result(reason, error=error)
                calls = [item for item in output if item['type'] == 'function_call']
                if not calls:
                    items = [{'role': 'user', 'content': _NO_CALL}]
                    episode.remind(text, _NO_CALL)
                    continue
                outcomes = episode.execute(
                    [(call['name'], _arguments(call['arguments'])) for call in calls]
                )
                if outcomes is None:
                    return episode.result('completed', episode.answers(text))
                items = [
                    {'type': 'function_call_output', 'call_id': call['call_id'], 'output': result}
                    for call, (result, _) in zip(calls, outcomes)
                ]
                for item in items:
                    episode.say('tool', item)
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
