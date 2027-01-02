"""Interpret CLI JSON events as observations, never executable Session actions.

Claude usage is per assistant message until a result arrives with the run's totals so far
(see :func:`~deepgym.agents.cli_usage.result_usage`). Codex reports usage only at
``turn.completed`` (the entire user task, not one model call).
Unknown event types remain in the Session's raw nested events for forward fidelity.
"""

from __future__ import annotations

import functools
import operator
import re
from collections.abc import Sequence
from typing import Literal, NamedTuple

from pydantic import JsonValue

from deepgym.agents.base import (
    TASK_TRIGGERS_SAFETY,
    BudgetTracker,
    Cost,
    TerminationReason,
    TokenPrices,
    Usage,
)
from deepgym.agents.cli_failures import (
    CLAUDE_BILLING,
    CLAUDE_FAILED_REQUESTS,
    CODEX_CUT_REPLY,
    CallFailure,
    codex_error_reason,
    codex_status,
    failed_call,
)
from deepgym.agents.cli_usage import result_usage, token_usage
from deepgym.agents.providers import OUTPUT_BLOCKED, same_model
from deepgym.json_reading import json_dict
from deepgym.redaction import MARK
from deepgym.traces.cli_turns import CODEX_NO_TURNS, CODEX_NOTICES

# What Claude Code names as the model of a message it wrote itself, such as an API error.
_SYNTHETIC_MODEL = '<synthetic>'
# Codex's events name a model only here: the provider served another than the one requested.
_CODEX_REROUTE = re.compile(
    r'model rerouted: (?P<requested>\S+) -> (?P<served>\S+) \((?P<why>.+)\)'
)
# The reasons Codex gives for a reroute the provider's safety system made.
_SAFETY_REROUTES = frozenset({'HighRiskCyberActivity'})


# Where an event holds its reply: the keys down to a text, and a text block's list index.
_Path = tuple[str | int, ...]


def _text_blocks(content: list[JsonValue]) -> list[int]:
    """The indices of the text blocks in a Claude Code message's *content*."""
    return [
        index
        for index, block in enumerate(content)
        if isinstance(block, dict)
        and block.get('type') == 'text'
        and isinstance(block.get('text'), str)
    ]


def _reply_paths(event: dict[str, JsonValue]) -> tuple[_Path, ...]:
    """Where *event* holds the reply it gives: a Claude Code message's text blocks, a
    result's text, or a Codex agent message's text."""
    if event['type'] == 'assistant':
        blocks = _text_blocks(event['message']['content'])
        return tuple(('message', 'content', index, 'text') for index in blocks)
    if event['type'] == 'result':
        return (('result',),)
    return (('item', 'text'),)


def _read(event: JsonValue, paths: tuple[_Path, ...]) -> str:
    """The texts at *paths* in *event* (a value that is none as :class:`str` writes it), joined
    by newlines; :data:`MARK` whole when redaction renamed a key on one (a found value can
    spell it): it changes no type and no length."""
    try:
        return '\n'.join(str(functools.reduce(operator.getitem, path, event)) for path in paths)
    except KeyError:
        return MARK


class _Said(NamedTuple):
    """*head* and then the CLI's own words, read from *event* at *paths* when shown."""

    head: str
    event: dict[str, JsonValue]
    paths: tuple[_Path, ...]

    def __str__(self) -> str:
        return self.head + _read(self.event, self.paths)


_Error = str | _Said
# How a run ends that another model than the one requested answered, or that the requested
# model refused, and why. No later event changes it.
_Outcome = tuple[Literal['model_mismatch', 'safety_check', 'refusal', 'provider_error'], _Error]


class CliEvents:
    """Track a CLI stream while leaving all side effects to the CLI process.

    Turns are unique Claude assistant messages or completed Codex activity items, less those
    that are no turn (:data:`~deepgym.traces.cli_turns.CODEX_NO_TURNS`).
    Neither JSON stream exposes every request before it executes; caps are enforced
    at observed event boundaries with supervisor polling latency. A cancelled run's
    token usage can be incomplete. Cost provenance states that limitation.

    The model each reply names goes to the tracker's ``served_models``. Claude Code names
    one on every assistant message; those of the subagents it starts are not counted.
    Codex's events name one only when the provider served another than the one requested;
    its log names the requested one (see :mod:`deepgym.cli_codex_log`). A reply
    from another model stops the run as ``model_mismatch`` (see :func:`same_model`), unless
    a stop was already requested, and keeps that no verdict only before the policy's first
    action (see :meth:`finish`). A reroute the provider's safety system made after the first
    model output stops it as ``safety_check`` instead (see :meth:`_rerouted`).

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
        self._unprompted = False  # no model output came before the reply that set the outcome
        self.completed = False
        self._completed_at = -1  # the place of the last event that said so
        self._current = -1  # which event consume reads, counting every event it was handed
        self._reply: _Said | None = None  # the reply, where it is in the event it came from
        self._reply_at = -1  # that event's place among the events consume was handed
        self._error: _Error | None = None
        self._error_reason: CallFailure = 'error'
        self._answered = False  # the model's own output arrived in this run
        self._task_blocked = False  # the safety system blocked a call before any such output
        self._out_of_credit = False  # Claude Code said the account could not pay for a call
        self._request_failed = False  # so Claude Code named a call in its last message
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
        self._current += 1
        first_stop = self.stop_reason
        try:
            if not isinstance(event.get('type'), str):
                raise ValueError('CLI event requires a string type')
            if self.provider == 'anthropic':
                self._claude(event)
            else:
                self._codex(event)
        except (ValueError, TypeError) as exc:
            self._error = f'Invalid {self.provider} CLI event: {exc}'
            self._error_reason = 'error'
        if self.outcome:  # another model answered or the model refused: nothing changes that
            self.stop_reason, self._error = self.outcome
            return self.stop_reason
        if first_stop is not None:
            self.stop_reason = first_stop
            return first_stop
        if self._error:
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

    def finish(
        self, exit_code: int, stop_reason: str | None, *, first_action: bool = False
    ) -> TerminationReason:
        """Validate terminal evidence and label incomplete accounting on interruption.

        A reply from another model keeps its ``model_mismatch``, no verdict, only before the
        policy's first action: on its *first_action*, before any model output. Nothing the
        policy runs can print it then, and none of its content is in the conversation. Later
        a real swap may be one its content set off (a provider's safety reroute, say), and
        where a wrapper starts the CLI the line may be the agent's own, written into the CLI's
        output: the run ends as ``error``, scored, whatever the host relay saw. A Codex run
        that the provider's safety system blocked before any model output keeps its
        ``provider_error`` only on the *first_action* too, and so does a run whose first model
        call failed otherwise its ``setup_error``: a later one ends as ``error``.

        A CLI can fail after its work: Claude Code exits with 1 if a full disk cut some of the
        events it printed. So its exit code is no error if the last event it printed says that
        the run completed. The policy can print that event too, and end the CLI. That gains it only
        what the verifier gives for the state it left.

        Args:
            exit_code: Supervised process exit code.
            stop_reason: Supervisor deadline or event-bound stop reason.
            first_action: Whether the run was the policy's first action in its session.

        Returns:
            The observed episode termination reason.
        """
        reason = self.stop_reason or stop_reason
        if reason == 'model_mismatch' and not (first_action and self._unprompted):
            reason = 'error'
        if reason == 'provider_error' and self._task_blocked and not first_action:
            reason = 'error'
        if reason == 'setup_error' and not first_action:
            reason = 'error'
        passthrough = ('turn_budget', 'time_budget', 'cost_budget', 'output_limit')
        decided = (
            'provider_error',
            'setup_error',
            'error',
            'model_mismatch',
            'safety_check',
            'refusal',
        )
        if reason not in (*passthrough, *decided):
            counted = self._reported_usage and not self._unreported_messages
            ended_well = counted and self._completed_at == self._current
            if self._error is None and exit_code != 0 and not ended_well:
                self._error = f'{self.provider} CLI exited with code {exit_code}'
            if self._error is None and not self.completed:
                self._error = f'{self.provider} CLI exited without a terminal completion event'
            if self._error is None and not counted:
                self._error = f'{self.provider} CLI completed without token usage'
            reason = self._error_reason if self._error else 'completed'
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

    @property
    def final_text(self) -> str:
        """The run's final reply, read from the event it came from when asked. Once the run
        has ended the runtime has redacted every event it handed out again, kept or not,
        against all the run's output (see :func:`~deepgym.json_redaction.hide_found`), so
        this is the copy to keep."""
        return '' if self._reply is None else str(self._reply)

    @property
    def error(self) -> str | None:
        """Why the run failed, if it did. The CLI's own words in it (a refusal, a failed
        call's message) are read from their event when asked, as :attr:`final_text` is."""
        return None if self._error is None else str(self._error)

    def plain_reply(self, plain_events: Sequence[dict[str, JsonValue]]) -> str:
        """Return the reply :attr:`final_text` holds, read from the same event in
        *plain_events* (see :attr:`~deepgym.cli_runtime.CliExecution.plain_events`) with only
        the run's own secrets redacted, for the final verifier; ``final_text`` without it.

        Args:
            plain_events: Every event this reader was handed, in order.
        """
        if self._reply is None or self._reply_at >= len(plain_events):
            return self.final_text
        return _read(plain_events[self._reply_at], self._reply.paths)

    def _take_reply(self, event: dict[str, JsonValue]) -> None:
        """Take the reply *event* gives as :attr:`final_text`: where it is is fixed now,
        while redaction has changed no key of it (see :func:`_reply_paths`)."""
        self._reply, self._reply_at = _Said('', event, _reply_paths(event)), self._current

    def _complete(self) -> None:
        """Note that the CLI says its run completed, and which event says so."""
        self.completed, self._completed_at = True, self._current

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
            self._unprompted = not self._answered

    def _rerouted(self, requested: str, served: str, why: str) -> _Outcome:
        """Say how a reroute Codex reports ends the run.

        The boundary is the first model output: any reasoning, message or action. After it
        the model's own content is in the conversation, so a reroute the provider's safety
        system makes is the conversation's doing: the run is scored as it stands
        (``safety_check``), like a refusal. Before it the task itself set the reroute off,
        and its error says so: the run keeps no verdict on the agent's first action, and on a
        later one ends as ``error``, scored (see :meth:`finish`). Any other reroute is
        another model answering, whenever it comes.
        """
        notice = f'Requested model {requested}, but {served} answered ({why})'
        if why not in _SAFETY_REROUTES:
            return 'model_mismatch', notice
        if self._answered:
            return 'safety_check', notice
        return 'model_mismatch', f'{TASK_TRIGGERS_SAFETY}: {notice}'

    def _refused(self, event: dict[str, JsonValue], paths: tuple[_Path, ...]) -> None:
        """End the run on a refusal of the requested model; the texts *event* holds at
        *paths* are the CLI's words for it.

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
        head = '' if self._answered else f'{TASK_TRIGGERS_SAFETY}: '
        said = _Said(head, event, paths) if _read(event, paths) else f'{head}The model refused'
        self.outcome = ('refusal' if self._answered else 'provider_error'), said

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
            message = json_dict(event.get('message'), 'assistant message')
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
            self._request_failed = event.get('error') in CLAUDE_FAILED_REQUESTS
            if event.get('error') == CLAUDE_BILLING:
                self._out_of_credit = True
            if message.get('usage') is None:
                self._messages.setdefault(identity, None)
                self._unreported_messages.add(identity)
                self.tracker.cost = Cost(provenance='Claude assistant message omitted token usage')
                if self.tracker.budget.max_cost_usd is not None:
                    raise ValueError('assistant usage is required for a finite USD budget')
            else:
                usage = token_usage(json_dict(message['usage'], 'assistant usage'), self.provider)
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
            texts = [content[index]['text'] for index in _text_blocks(content)]
            if texts:
                self._take_reply(event)
            if self.tracker.cut_at_output_limit(message.get('stop_reason')):
                self.stop_reason = 'output_limit'
            # The CLI writes this message when a refusal ends the run. A subagent's is
            # under the call that started it, and the main thread goes on.
            if message.get('stop_reason') == 'refusal' and event.get('parent_tool_use_id') is None:
                self._refused(event, _reply_paths(event))
        elif kind == 'user':
            # The CLI asks the model again after a reply that it could not use, such as a tool call
            # that it could not parse, and prints nothing of that reply. After a refusal it does so
            # too, but whose that is says _refused.
            if event.get('isSynthetic') is True and not event.get('refusal_retry'):
                self._answered = True
        elif kind == 'result':
            subtype = event.get('subtype')
            if subtype == 'error_max_turns':
                self.stop_reason = 'turn_budget'
            elif subtype == 'error_max_budget_usd':
                self.stop_reason = 'cost_budget'
            elif event.get('stop_reason') == 'refusal':
                self._refused(event, (('result',),) if isinstance(event.get('result'), str) else ())
            elif event.get('is_error') is True or subtype != 'success':
                said = next((key for key in ('errors', 'result') if event.get(key)), None)
                words = _Said('', event, ((said,),)) if said else str(subtype)
                status = event.get('api_error_status')
                # An end with no HTTP status and no failed request is a reply's: one that was cut,
                # say, of which the CLI prints nothing if all of it was thinking.
                request = type(status) is int or self._request_failed
                if not request or OUTPUT_BLOCKED in str(words):
                    self._answered = True
                self._failed(words, status)
            else:
                self._complete()
                if isinstance(event.get('result'), str):
                    self._take_reply(event)
            usage = result_usage(event)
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
            item = json_dict(event.get('item'), 'completed item')
            identity = item.get('id')
            if not isinstance(identity, str) or not identity:
                raise ValueError('completed item requires an id')
            if identity in self._seen:
                return
            self._seen.add(identity)
            if item.get('type') not in CODEX_NO_TURNS:
                self.tracker.turns += 1
            if item.get('type') not in CODEX_NOTICES:
                self._answered = True
            if item.get('type') == 'agent_message':
                if not isinstance(item.get('text'), str):
                    raise ValueError('agent_message requires text')
                self._take_reply(event)
            elif item.get('type') == 'error' and isinstance(item.get('message'), str):
                if reroute := _CODEX_REROUTE.fullmatch(item['message']):
                    self._served(reroute['served'], self._rerouted(**reroute.groupdict()))
        elif kind == 'item.started':  # printed before the CLI runs the model's command
            if json_dict(event.get('item'), 'started item').get('type') not in CODEX_NOTICES:
                self._answered = True
        elif kind == 'turn.completed':
            usage = token_usage(json_dict(event.get('usage'), 'turn usage'), self.provider)
            self._record_usage(usage)
            self._complete()
        elif kind == 'error':
            # exec can strip willRetry; only a terminal event/exit proves failure.
            json_dict(event.get('error', event), 'CLI error')
        elif kind == 'turn.failed':
            detail = json_dict(event.get('error', event), 'CLI error')
            said = ('error', 'message') if 'error' in event else ('message',)
            words = _Said('', event, (said,)) if detail.get('message') else 'CLI turn failed'
            if codex_error_reason(detail) == 'provider_error':
                self._error, self._error_reason = words, 'provider_error'
            else:  # no code: the message is all there is
                if CODEX_CUT_REPLY.match(str(words)):  # there was a reply, if only of thinking
                    self._answered = True
                self._failed(words, codex_status(str(words)))

    def _failed(self, words: _Error, status: JsonValue) -> None:
        """Keep the error of a model call that failed with *words*, the CLI's for it, and
        HTTP *status*: :func:`failed_call` ends its error with them."""
        message = str(words)
        self._error_reason, error = failed_call(
            message, status, answered=self._answered, out_of_credit=self._out_of_credit
        )
        head = error.removesuffix(message)
        self._task_blocked = head.startswith(TASK_TRIGGERS_SAFETY)
        self._error = words._replace(head=head) if isinstance(words, _Said) else error
