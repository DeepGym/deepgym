"""Interpret CLI JSON events as observations, never executable Session actions.

Claude usage is per assistant message until a result arrives with the run's totals so far
(see :func:`_result_usage`). Codex reports usage only at ``turn.completed`` (the entire
user task, not one model call).
Unknown event types remain in the Session's raw nested events for forward fidelity.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import JsonValue

from deepgym.agents.base import (
    TASK_TRIGGERS_SAFETY,
    BudgetTracker,
    Cost,
    TerminationReason,
    TokenPrices,
    Usage,
)
from deepgym.agents.providers import same_model

# What Claude Code names as the model of a message it wrote itself, such as an API error.
_SYNTHETIC_MODEL = '<synthetic>'
# Codex names a model only here: the provider served another than the one requested.
_CODEX_REROUTE = re.compile(
    r'model rerouted: (?P<requested>\S+) -> (?P<served>\S+) \((?P<why>.+)\)'
)
# The reasons Codex gives for a reroute the provider's safety system made.
_SAFETY_REROUTES = frozenset({'HighRiskCyberActivity'})
# How a run ends that another model than the one requested answered, or that the requested
# model refused, and why. No later event changes it.
_Outcome = tuple[Literal['model_mismatch', 'safety_check', 'refusal', 'provider_error'], str]

_PROVIDER_CODES = frozenset(
    {
        'usageLimitExceeded',
        'rateLimitExceeded',
        'serverOverloaded',
        'internalServerError',
        'unauthorized',
    }
)
_PROVIDER_TRANSPORT_CODES = frozenset(
    {
        'httpConnectionFailed',
        'responseStreamConnectionFailed',
        'responseStreamDisconnected',
        'responseTooManyFailedAttempts',
    }
)


def _codex_error_reason(detail: dict[str, JsonValue]) -> Literal['error', 'provider_error']:
    """Classify only explicit provider codes; message-only exec errors stay generic."""
    code = detail.get('codexErrorInfo')
    if isinstance(code, str) and code in _PROVIDER_CODES:
        return 'provider_error'
    if isinstance(code, dict) and len(code) == 1:
        name, metadata = next(iter(code.items()))
        if name in _PROVIDER_TRANSPORT_CODES and isinstance(metadata, dict):
            status = metadata.get('httpStatusCode')
            if status is None or (
                type(status) is int and (status in (401, 403, 408, 429) or 500 <= status <= 599)
            ):
                return 'provider_error'
    return 'error'


def _object(value: JsonValue, label: str) -> dict[str, JsonValue]:
    if not isinstance(value, dict):
        raise ValueError(f'{label} must be a JSON object')
    return value


def _tokens(data: dict[str, JsonValue], key: str, *, optional: bool = False) -> int:
    value = data.get(key, 0 if optional else None)
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f'{key} must be a non-negative integer')
    return value


def _usage(data: dict[str, JsonValue], provider: str) -> Usage:
    codex = provider == 'openai'
    cached = _tokens(
        data, 'cached_input_tokens' if codex else 'cache_read_input_tokens', optional=True
    )
    written = _tokens(
        data, 'cache_write_input_tokens' if codex else 'cache_creation_input_tokens', optional=True
    )
    input_tokens = _tokens(data, 'input_tokens')
    if codex:
        # Codex counts the cached and the cache-written tokens inside input_tokens.
        input_tokens -= cached + written
        if input_tokens < 0:
            raise ValueError('cached and cache-written input tokens exceed input_tokens')
    return Usage(
        input_tokens=input_tokens,
        output_tokens=_tokens(data, 'output_tokens'),
        cache_read_tokens=cached,
        cache_write_tokens=written,
        # A part of output_tokens, which only Codex reports.
        reasoning_tokens=(
            _tokens(data, 'reasoning_output_tokens')
            if codex and 'reasoning_output_tokens' in data
            else None
        ),
    )


def _result_usage(result: dict[str, JsonValue]) -> Usage | None:
    """Read the run's token totals so far from a Claude Code result; None when it has none.

    ``modelUsage`` counts every model call of the run by model, a subagent's included.
    ``usage`` is one turn of the main thread, and a run whose subagent ran in the background
    has a result for each of its turns, so it is read only from a result without
    ``modelUsage``.
    """
    by_model = result.get('modelUsage')
    if by_model is None:
        usage = result.get('usage')
        return None if usage is None else _usage(_object(usage, 'result usage'), 'anthropic')
    models = (_object(model, 'model usage') for model in _object(by_model, 'modelUsage').values())
    return sum(
        (
            Usage(
                input_tokens=_tokens(model, 'inputTokens'),
                output_tokens=_tokens(model, 'outputTokens'),
                cache_read_tokens=_tokens(model, 'cacheReadInputTokens', optional=True),
                cache_write_tokens=_tokens(model, 'cacheCreationInputTokens', optional=True),
            )
            for model in models
        ),
        Usage(),
    )


class CliEvents:
    """Track a CLI stream while leaving all side effects to the CLI process.

    Turns are unique Claude assistant messages or completed Codex activity items.
    Neither JSON stream exposes every request before it executes; caps are enforced
    at observed event boundaries with supervisor polling latency. A cancelled run's
    token usage can be incomplete. Cost provenance states that limitation.

    The model each reply names goes to the tracker's ``served_models``. Claude Code names
    one on every assistant message; those of the subagents it starts are not counted.
    Codex names one only when the provider served another than the one requested. A reply
    from another model stops the run as ``model_mismatch`` (see :func:`same_model`), unless
    a stop was already requested. A reroute the provider's safety system made after the
    first model output stops it as ``safety_check`` instead (see :meth:`_rerouted`).

    A Claude Code run the requested model refused stops as ``refusal`` after the first
    model output, and with no verdict before it (see :meth:`_refused`).

    Args:
        provider: CLI event dialect.
        tracker: Episode accounting and monotonic deadline.
        prices: Optional caller-supplied rates for token estimates.
        model: Model id requested of the CLI; None leaves Claude Code's replies unchecked.
    """

    def __init__(
        self,
        provider: Literal['anthropic', 'openai'],
        tracker: BudgetTracker,
        prices: TokenPrices | None = None,
        *,
        model: str | None = None,
    ) -> None:
        self.provider = provider
        self.tracker = tracker
        self.prices = prices
        self.model = model
        self.outcome: _Outcome | None = None
        self.completed = False
        self.final_text = ''
        self.error: str | None = None
        self._error_reason: Literal['error', 'provider_error'] = 'error'
        self._answered = False  # the model's own output arrived in this run
        self.stop_reason: TerminationReason | None = None
        self._seen: set[str] = set()
        self._messages: dict[str, Usage | None] = {}
        self._unreported_messages: set[str] = set()
        self._reported_usage = False
        self.tracker.cost = Cost(provenance='CLI usage/cost not yet reported')

    def consume(self, event: dict[str, JsonValue]) -> str | None:
        """Consume one event and request supervisor termination when a bound fires.

        Args:
            event: One decoded stdout JSON object.

        Returns:
            A termination reason, or None to keep reading.
        """
        first_stop = self.stop_reason
        try:
            if not isinstance(event.get('type'), str):
                raise ValueError('CLI event requires a string type')
            if self.provider == 'anthropic':
                self._claude(event)
            else:
                self._codex(event)
        except (ValueError, TypeError) as exc:
            self.error = f'Invalid {self.provider} CLI event: {exc}'
            self._error_reason = 'error'
        if self.outcome:  # another model answered or the model refused: nothing changes that
            self.stop_reason, self.error = self.outcome
            return self.stop_reason
        if first_stop is not None:
            self.stop_reason = first_stop
            return first_stop
        if self.error:
            self.stop_reason = self._error_reason
        elif self.tracker.remaining_seconds <= 0:
            self.stop_reason = 'time_budget'
        elif (
            self.tracker.budget.max_cost_usd is not None
            and self.tracker.cost.usd is not None
            and self.tracker.cost.usd >= self.tracker.budget.max_cost_usd
        ):
            self.stop_reason = 'cost_budget'
        elif (
            not self.completed
            and self.tracker.budget.max_turns is not None
            and self.tracker.turns >= self.tracker.budget.max_turns
        ):
            self.stop_reason = 'turn_budget'
        return self.stop_reason

    def finish(self, exit_code: int, stop_reason: str | None) -> TerminationReason:
        """Validate terminal evidence and label incomplete accounting on interruption.

        Args:
            exit_code: Supervised process exit code.
            stop_reason: Supervisor deadline or event-bound stop reason.

        Returns:
            The observed episode termination reason.
        """
        reason = self.stop_reason or stop_reason
        passthrough = ('turn_budget', 'time_budget', 'cost_budget', 'output_limit')
        decided = ('provider_error', 'error', 'model_mismatch', 'safety_check', 'refusal')
        if reason not in (*passthrough, *decided):
            if self.error is None and exit_code != 0:
                self.error = f'{self.provider} CLI exited with code {exit_code}'
            if self.error is None and not self.completed:
                self.error = f'{self.provider} CLI exited without a terminal completion event'
            if self.error is None and (not self._reported_usage or self._unreported_messages):
                self.error = f'{self.provider} CLI completed without token usage'
            reason = self._error_reason if self.error else 'completed'
        if reason != 'completed':
            self.tracker.cost = self.tracker.cost.model_copy(
                update={
                    'provenance': self.tracker.cost.provenance
                    + '; incomplete observed CLI subtotal: additional usage may be unreported',
                }
            )
        return reason

    def hold_usage(self, *, completed: bool) -> None:
        """Hold the run's usage and cost, as the agent's result reports them, for the
        trace's unattached usage: a CLI run is one step, recorded before its usage is known.

        Args:
            completed: Whether the run completed, so the CLI reported all its usage.
        """
        usage = self.tracker.usage if self._reported_usage else None
        complete = completed and not self._unreported_messages
        self.tracker.hold(usage, self.tracker.cost.usd, complete=complete)

    def _served(self, model: JsonValue, rerouted: _Outcome | None = None) -> None:
        """Note the model a reply names (None when it names none), and the first reply that
        another model than the one requested wrote: *rerouted* is the CLI's own word for
        it, else the name decides. A stop already requested outranks a reply that follows
        it: the run is ending as it stood."""
        name = model if isinstance(model, str) and model else None
        self.tracker.served_models.append(name)
        if rerouted is None and name and self.model and not same_model(self.model, name):
            rerouted = 'model_mismatch', f'Requested model {self.model}, but {name} answered'
        if self.stop_reason is None:
            self.outcome = rerouted

    def _rerouted(self, requested: str, served: str, why: str) -> _Outcome:
        """Say how a reroute Codex reports ends the run.

        The boundary is the first model output: any reasoning, message or action. After it
        the model's own content is in the conversation, so a reroute the provider's safety
        system makes is the conversation's doing: the run is scored as it stands
        (``safety_check``), like a refusal. Before it the task itself set the reroute off,
        so the run keeps no verdict and its error says so. Any other reroute is another
        model answering, whenever it comes.
        """
        notice = f'Requested model {requested}, but {served} answered ({why})'
        if why not in _SAFETY_REROUTES:
            return 'model_mismatch', notice
        if self._answered:
            return 'safety_check', notice
        return 'model_mismatch', f'{TASK_TRIGGERS_SAFETY}: {notice}'

    def _refused(self, said: JsonValue) -> None:
        """End the run on a refusal of the requested model; *said* is the CLI's text for it.

        Claude Code asks the same model once more after a refusal, so what it reports is a
        refusal that ended the run. The boundary is the first model output, as for a safety
        reroute (see :meth:`_rerouted`). After it the run is scored as it stands
        (``refusal``). Before it the task itself set the refusal off, so the run keeps no
        verdict (``provider_error``, since no other model answered) and its error says so.
        A stop this reader already asked for outranks it, and so does another model
        answering: a refusal in that model's reply is not the requested model's.
        """
        if self.stop_reason is not None or self.outcome:
            return
        text = said if isinstance(said, str) and said else 'The model refused'
        if self._answered:
            self.outcome = 'refusal', text
        else:
            self.outcome = 'provider_error', f'{TASK_TRIGGERS_SAFETY}: {text}'

    def _record_usage(self, usage: Usage, *, cumulative: bool = False) -> None:
        if cumulative:
            if any(
                value < getattr(self.tracker.usage, key)
                for key, value in usage.model_dump(exclude_none=True).items()
            ):
                raise ValueError('cumulative result usage is below observed assistant usage')
            self.tracker.usage = usage
            self._unreported_messages.clear()
        else:
            self.tracker.usage = self.tracker.usage + usage
        self._reported_usage = True
        self.tracker.cost = (
            self.prices.estimate(self.tracker.usage)
            if self.prices is not None
            else Cost(provenance='CLI reported token usage; USD unavailable without caller rates')
        )
        if self._unreported_messages:
            self.tracker.cost = Cost(
                provenance='Some Claude assistant messages omitted token usage'
            )

    def _claude(self, event: dict[str, JsonValue]) -> None:
        kind = event['type']
        if kind == 'assistant':
            message = _object(event.get('message'), 'assistant message')
            identity = message.get('id')
            if not isinstance(identity, str) or not identity:
                raise ValueError('assistant message requires an id')
            if identity not in self._messages:
                self.tracker.turns += 1
                model = message.get('model')
                # Not a subagent's reply, and not a message the CLI wrote itself.
                if event.get('parent_tool_use_id') is None and model != _SYNTHETIC_MODEL:
                    self._served(model)
            if message.get('model') != _SYNTHETIC_MODEL:  # the CLI words its own notices as one
                self._answered = True
            if message.get('usage') is None:
                self._messages.setdefault(identity, None)
                self._unreported_messages.add(identity)
                self.tracker.cost = Cost(provenance='Claude assistant message omitted token usage')
                if self.tracker.budget.max_cost_usd is not None:
                    raise ValueError('assistant usage is required for a finite USD budget')
            else:
                usage = _usage(_object(message['usage'], 'assistant usage'), self.provider)
                previous = self._messages.get(identity) or Usage()
                delta = {
                    key: value - getattr(previous, key)
                    for key, value in usage.model_dump(exclude_none=True).items()
                }
                if any(value < 0 for value in delta.values()):
                    raise ValueError('assistant message usage counters regressed')
                self._messages[identity] = usage
                self._unreported_messages.discard(identity)
                self._record_usage(Usage(**delta))
            content = message.get('content')
            if not isinstance(content, list):
                raise ValueError('assistant content must be an array')
            texts = [
                block['text']
                for block in content
                if isinstance(block, dict)
                and block.get('type') == 'text'
                and isinstance(block.get('text'), str)
            ]
            if texts:
                self.final_text = '\n'.join(texts)
            if self.tracker.cut_at_output_limit(message.get('stop_reason')):
                self.stop_reason = 'output_limit'
            # The CLI writes this message when a refusal ends the run. A subagent's is
            # under the call that started it, and the main thread goes on.
            if message.get('stop_reason') == 'refusal' and event.get('parent_tool_use_id') is None:
                self._refused('\n'.join(texts))
        elif kind == 'result':
            subtype = event.get('subtype')
            if subtype == 'error_max_turns':
                self.stop_reason = 'turn_budget'
            elif subtype == 'error_max_budget_usd':
                self.stop_reason = 'cost_budget'
            elif event.get('stop_reason') == 'refusal':
                self._refused(event.get('result'))
            elif event.get('is_error') is True or subtype != 'success':
                self.error = str(event.get('errors') or event.get('result') or subtype)
            else:
                self.completed = True
                if isinstance(event.get('result'), str):
                    self.final_text = event['result']
            usage = _result_usage(event)
            if usage is not None:
                self._record_usage(usage, cumulative=True)
            if event.get('total_cost_usd') is not None:
                self.tracker.cost = Cost(
                    usd=event['total_cost_usd'],
                    provenance=(
                        'Claude Code result.total_cost_usd (CLI-reported, not billing verified)'
                    ),
                )

    def _codex(self, event: dict[str, JsonValue]) -> None:
        kind = event['type']
        if kind == 'item.completed':
            item = _object(event.get('item'), 'completed item')
            identity = item.get('id')
            if not isinstance(identity, str) or not identity:
                raise ValueError('completed item requires an id')
            if identity in self._seen:
                return
            self._seen.add(identity)
            self.tracker.turns += 1
            if item.get('type') != 'error':  # an error item is the CLI's own notice
                self._answered = True
            if item.get('type') == 'agent_message':
                if not isinstance(item.get('text'), str):
                    raise ValueError('agent_message requires text')
                self.final_text = item['text']
            elif item.get('type') == 'error' and isinstance(item.get('message'), str):
                if reroute := _CODEX_REROUTE.fullmatch(item['message']):
                    self._served(reroute['served'], self._rerouted(**reroute.groupdict()))
        elif kind == 'turn.completed':
            self._record_usage(_usage(_object(event.get('usage'), 'turn usage'), self.provider))
            self.completed = True
        elif kind == 'error':
            # exec can strip willRetry; only a terminal event/exit proves failure.
            _object(event.get('error', event), 'CLI error')
        elif kind == 'turn.failed':
            detail = event.get('error', event)
            detail = _object(detail, 'CLI error')
            self.error = str(detail.get('message') or 'CLI turn failed')
            self._error_reason = _codex_error_reason(detail)
