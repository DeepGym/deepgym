"""Record a session's trace to disk while the episode runs.

Each trace is an append-only JSONL file of events: ``start`` (provenance and task),
``reset`` (the first observation), one ``step`` per action, ``messages`` and ``usage`` for
model messages and usage on no step, ``usage_incomplete`` once a model call reported
none, the agent's ``final_reply`` before each grade, for a desktop episode the
``files_changed`` on disk before its first grade (or ``files_unlisted``, why they are not
known), one ``result`` per grade (the last is the verdict) and ``end``. Every event is
flushed when it happens, so a crash loses at most the record being written.
:func:`load_trace` rebuilds a :class:`Trace` from whatever reached the disk; a trace that
was never scored is incomplete.
"""

from __future__ import annotations

import logging
import os
import re
import shlex
import threading
import time
from collections.abc import Callable, Collection, Iterator, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, TextIO, TypeVar
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, ValidationError
from pydantic_core import from_json

from deepgym.cli_runtime import CliExecution, CliExecutionError, CliRequest, EventObserver
from deepgym.error_text import error_trace
from deepgym.exceptions import DeepGymError, SandboxError, SessionClosedError
from deepgym.file_listing import ChangedFile, FileStat, changed_files
from deepgym.json_reading import read_json
from deepgym.models import (
    Action,
    MultiTurnEnvironment,
    Observation,
    RunResult,
    Trajectory,
    is_verdict,
)
from deepgym.redaction import redactor
from deepgym.secret_finding import Found
from deepgym.session import Session, StepResult
from deepgym.tools import HttpTool
from deepgym.traces.cli_turns import count_turns
from deepgym.traces.redacted import redact_error, redact_trajectory, redacted_event
from deepgym.traces.schema import (
    TRACE_SCHEMA_VERSION,
    Provenance,
    Trace,
    TraceMessage,
    TraceStep,
    TraceSummary,
    Usage,
    Usd,
    json_text,
    sum_usage,
)

_T = TypeVar('_T')

logger = logging.getLogger(__name__)

UNFINISHED = 'trace ended before the episode was closed (process crashed or was killed?)'
TRACE_READ_ERRORS = (OSError, ValueError, KeyError, TypeError, DeepGymError)
"""What :func:`load_trace` and :func:`read_summary` raise for a file they can't read: an
I/O error, a file that isn't a trace or has a corrupt record (DeepGymError), or a record
that doesn't match the schema (ValidationError, a ValueError; KeyError or TypeError for
missing or mistyped fields they read themselves)."""
# How TracedSession begins step and reset records: json_text keeps the event key first.
_STEP_RECORD = b'{"event":"step"'
_RESET_RECORD = b'{"event":"reset"'
# A step record of a CLI run, as TracedSession writes one: its events are read for its turns.
_CLI_STEP_RECORD = re.compile(
    rb'\{"event":"step","step":\{"index":\d+,"action":\{"action_type":"cli"'
)
# What comes after the action and its messages in a step record: what the step produced. For a
# CLI run that is the output its events were read from, about as long as they are, and it holds
# no other turn.
_OBSERVATION = b',"observation":'


class _UsageEvent(BaseModel):
    """A ``usage`` event: model calls that led to no action, and what they cost."""

    model_config = ConfigDict(frozen=True)
    usage: Usage
    cost_usd: Usd | None


class _MessagesEvent(BaseModel):
    """A ``messages`` event: model messages no step followed."""

    model_config = ConfigDict(frozen=True)
    messages: tuple[TraceMessage, ...]


def traces_dir() -> Path:
    """Directory traces are written to: ``$DEEPGYM_TRACES_DIR``, default ``~/.deepgym/traces``."""
    return Path(os.environ.get('DEEPGYM_TRACES_DIR') or Path.home() / '.deepgym' / 'traces')


class TracedSession:
    """Drive a :class:`Session` and record its trace as each event happens.

    Usage::

        with dg.trace(env, AgentMeta(name='react', model='Qwen/Qwen3-8B')) as tr:
            obs = tr.start()
            while not tr.done:
                action, messages = policy(obs)   # messages: list[TraceMessage]
                obs = tr.step(action, messages).observation
            tr.score()
        tr.trace.has_verdict

    When one reply issues several actions, step each one, passing the reply's messages
    and ``usage=`` with the first only: the others continue its turn (see
    :attr:`Trace.turns`), and the reply's tokens are counted once.

    Leaving the block closes the session. An exception, or leaving before ``score()``,
    keeps everything recorded so far and marks the trace incomplete. The trace keeps
    its own copies of actions, observations and results, so changing the objects
    passed in or returned never changes it. Concurrent calls run one at a time.

    The file is written redacted (see :func:`~deepgym.traces.redacted.redacted_event`):
    in every key and string but the schema's own, every value that looks like a credential,
    and any value found that way in an earlier event, is ``[REDACTED]``. :attr:`trace` and
    :attr:`trajectory` are redacted the same way. The session, the final verifier and the
    results :meth:`score` returns hold what the agent and the verifier wrote.
    """

    def __init__(
        self,
        session: Session,
        env: MultiTurnEnvironment,
        provenance: Provenance,
        path: Path | None = None,
    ) -> None:
        self.trace_id = uuid4().hex
        self.path = path or traces_dir() / f'{self.trace_id}.jsonl'
        self._session = session
        self._env = env
        self._provenance = provenance.model_copy(deep=True)
        self._initial: Observation | None = None
        self._steps: list[TraceStep] = []
        self._results: list[RunResult] = []
        self._final_reply: str | None = None
        self._unattached_messages: list[TraceMessage] = []
        self._unattached: list[tuple[Usage, float | None]] = []
        self._usage_complete = True
        # A desktop episode's files as start() listed them, until the first score() compares.
        self._files_before: dict[str, FileStat] | None = None
        self._files_changed: tuple[ChangedFile, ...] | None = None
        self._files_unlisted: str | None = None
        self._error: str | None = None
        self._finished_at: datetime | None = None
        self._file: TextIO | None = None
        self._session_closed = False
        self._lock = threading.Lock()
        self._scrub = redactor(session.trajectory.hidden, carry=True)  # as its CLI runs add to it

    @property
    def step_count(self) -> int:
        """How many steps the trace has recorded."""
        with self._lock:
            return len(self._steps)

    @property
    def done(self) -> bool:
        """Whether the episode has ended."""
        return self._session.done

    @property
    def looked_s(self) -> float:
        """Seconds of the episode that are not the agent's (see :attr:`Session.looked_s`)."""
        return self._session.looked_s

    @property
    def tools(self) -> tuple[HttpTool, ...]:
        """The API tools the environment declares, for tool-calling agents."""
        return self._session.tools

    @property
    def environment(self) -> MultiTurnEnvironment:
        """A detached copy of the session environment (see :attr:`Session.environment`)."""
        return self._session.environment

    @property
    def trajectory(self) -> Trajectory:
        """Return a copy of the session trajectory for an agent's result, redacted as the
        file's observations are (see :func:`~deepgym.traces.redacted.redact_trajectory`)."""
        with self._lock:
            return redact_trajectory(self._session.trajectory)[0]

    @property
    def trace(self) -> Trace:
        """A copy of everything recorded so far, redacted as the file holds it (see
        :func:`redact_trace`)."""
        with self._lock:
            usage, cost_usd = sum_usage(self._unattached)
            # ponytail: redacted again from the start, in write_trace's event order; it
            # differs from the file only where the orders differ: a later grade's reply holds
            # a value an earlier grade's texts revealed, or a step one that a listing failure
            # at start revealed. Build it from the written records if that matters.
            return redact_trace(
                Trace(
                    trace_id=self.trace_id,
                    task=self._env.task,
                    provenance=self._provenance,
                    initial_observation=self._initial,
                    steps=tuple(self._steps),
                    result=self._results[-1] if self._results else None,
                    prior_results=tuple(self._results[:-1]),
                    final_reply=self._final_reply,
                    error=self._error,
                    unattached_messages=tuple(self._unattached_messages),
                    unattached_usage=usage,
                    unattached_cost_usd=cost_usd,
                    usage_complete=self._usage_complete,
                    files_changed=self._files_changed,
                    files_unlisted=self._files_unlisted,
                    finished_at=self._finished_at,
                ),
                self._session.trajectory.hidden,
            )

    def redact_error(self, error: str) -> str:
        """A copy of *error*, which the trace does not hold, redacted as an error in its next
        event would be: with every value the trace hid so far (see
        :func:`~deepgym.traces.redacted.redact_error`). For an agent's error as it stops, say,
        kept outside the trace. A value found in it is hidden in the trace's later events too."""
        with self._lock:
            return redact_error(error, self._scrub)

    def start(self) -> Observation:
        """Start the session and record its first observation.

        The trace file is created first, so even a failed setup leaves a trace. A desktop
        episode's files are listed once setup is done, for the first :meth:`score` to tell
        which ones changed (see :attr:`Trace.files_changed`).

        Raises:
            DeepGymError: If the trace is closed, or as :meth:`Session.start` (the error
                is recorded first).
            FileExistsError: If the trace file already exists.
        """
        with self._lock:
            self._check_open()
            self._open()
            observation = self._recorded(self._session.start)
            self._initial = observation.model_copy(deep=True)
            self._write({'event': 'reset', 'observation': self._initial})
            if self._env.desktop:
                self._files_before = self._list_files()
            return observation

    def step(
        self,
        action: Action,
        messages: Sequence[TraceMessage] = (),
        *,
        usage: Usage | None = None,
        cost_usd: float | None = None,
        timeout: float | None = None,
        only_done_ends: bool = False,
    ) -> StepResult:
        """Apply *action* and record it with the model *messages* that produced it.

        A step that raises is recorded with its error (and its observation, when the
        session applied the action before failing), then the exception propagates.

        Args:
            action: The agent's action.
            messages: Model messages new at this step, ending with the assistant reply
                that produced *action* (see :attr:`TraceStep.messages`).
            usage: Provider-reported tokens of the model calls since the previous step;
                pass a reply's usage with its first action only (see :attr:`TraceStep.usage`).
            cost_usd: What *usage* cost from your rates (the agents use ``TokenPrices``);
                None without rates.
            timeout: Optional action deadline forwarded to the session.
            only_done_ends: As for :meth:`Session.step`.

        Returns:
            The session's step result.

        Raises:
            DeepGymError: If the trace is closed or the episode isn't running (not
                started, ended or already scored: a verdict must match the state the
                trace ends in). Nothing is recorded then.
            pydantic.ValidationError: If *messages*, *usage* or *cost_usd* can't be
                recorded (a cost without usage, say); the action is not applied.
        """
        # Only if asked for: somebody's own stand-in for a session may not know the option.
        asked = {'only_done_ends': True} if only_done_ends else {}
        return self._capture(
            action,
            messages,
            lambda: self._session.step(action, timeout=timeout, **asked),
            usage=usage,
            cost_usd=cost_usd,
        )

    def run_cli(self, request: CliRequest, on_event: EventObserver) -> CliExecution:
        """Run and capture one CLI launch, with its events nested under that action.

        Args:
            request: The sandbox CLI and explicit credential-exposure opt-in.
            on_event: The agent's budget observer; never replays parsed commands.

        Returns:
            The supervised process result after its descendants have stopped.

        Raises:
            DeepGymError: If the trace cannot accept actions or CLI execution fails.
        """
        return self._capture(
            Action(action_type='cli', content=shlex.join(request.argv)),
            (),
            lambda: self._session.run_cli(request, on_event),
        )

    def record_unattached_messages(self, messages: Sequence[TraceMessage]) -> None:
        """Record model messages that no step followed, after any recorded before.

        The API tool agents record theirs when they finish: what they exchanged with the
        model since the last action, such as a closing answer, a refusal, or a reply cut
        off or failed. Calls add up, in order, in :attr:`Trace.unattached_messages`. Call
        it after the last step: a trace reads these after every step's messages, so a step
        recorded later would come before them, out of order.

        Args:
            messages: The messages, oldest first; none records nothing.

        Raises:
            SessionClosedError: If the trace is closed.
            pydantic.ValidationError: If *messages* can't be recorded; nothing is then.
        """
        with self._lock:
            self._check_open()
            event = _MessagesEvent(messages=tuple(messages))
            if event.messages:
                self._unattached_messages += event.messages
                self._write({'event': 'messages', **event.model_dump()})

    def record_unattached_usage(self, usage: Usage, cost_usd: float | None = None) -> None:
        """Record usage that belongs to no step; the trace's totals include it.

        The agents in :mod:`deepgym.agents` record it when they finish: an API agent's
        responses after its last action (a closing answer, a refusal, a reply cut off, one
        after which a budget ran out), and a CLI agent's whole run, whose one step is
        recorded before the CLI reports its usage. Calls add up in
        :attr:`Trace.unattached_usage`.

        Args:
            usage: Provider-reported tokens.
            cost_usd: What *usage* cost: from your rates (the agents use ``TokenPrices``),
                or a CLI's own reported total (Claude Code's ``total_cost_usd``); None
                without either.

        Raises:
            SessionClosedError: If the trace is closed.
            pydantic.ValidationError: If *cost_usd* isn't a finite amount of at least 0;
                nothing is recorded then.
        """
        with self._lock:
            self._check_open()
            event = _UsageEvent(usage=usage, cost_usd=cost_usd)
            self._unattached.append((event.usage, event.cost_usd))
            self._write({'event': 'usage', **event.model_dump()})

    def mark_usage_incomplete(self) -> None:
        """Record that some model call reported no usage, or only part of it.

        The trace's token totals are then a lower bound and its cost total None (see
        :attr:`Trace.usage_complete`).

        Raises:
            SessionClosedError: If the trace is closed.
        """
        with self._lock:
            self._check_open()
            self._usage_complete = False
            self._write({'event': 'usage_incomplete'})

    def record_served_models(self, models: Sequence[str]) -> None:
        """Record which models answered, as the replies named them (see
        :attr:`AgentMeta.served_models`). A list already recorded is not written again.

        Raises:
            SessionClosedError: If the trace is closed.
        """
        with self._lock:
            self._check_open()
            agent = self._provenance.agent
            if tuple(models) != agent.served_models:
                self._provenance = self._provenance.model_copy(
                    update={'agent': agent.model_copy(update={'served_models': tuple(models)})}
                )
                self._write({'event': 'served_models', 'models': tuple(models)})

    def record_agent_version(self, version: str | None) -> None:
        """Record the *version* of the agent system, if it names one, once that is known."""
        with self._lock:
            self._check_open()
            self._agent_version(version)

    def abandon(
        self, error_type: Literal['provider_error', 'setup_error', 'model_mismatch'], detail: str
    ) -> None:
        """End the episode with no verdict, as :meth:`Session.abandon`; :meth:`score` records it."""
        with self._lock:
            self._check_open()
            self._session.abandon(error_type, detail)

    def cut_short(self) -> None:
        """Mark the episode as cut short, as :meth:`Session.cut_short`."""
        with self._lock:
            self._check_open()
            self._session.cut_short()

    def record_error(self, error: str) -> None:
        """Record *error*, which ended the agent's run early, as :attr:`Trace.error`. If a step
        that failed ended it, the trace keeps the error of that step."""
        with self._lock:
            self._check_open()
            self._error = self._error or error

    def reply(self, text: str, *, recorded: str | None = None) -> None:
        """Keep the agent's final reply for the final verifier, and any copy for records, as
        :meth:`Session.reply`; :meth:`score` records it."""
        with self._lock:
            self._session.reply(text, recorded=recorded)

    def finalize_cli(self) -> None:
        """Finalize CLI containment without inventing an action in the trace.

        Raises:
            DeepGymError: If containment cleanup fails; the trace records the error.
        """
        with self._lock:
            self._check_open()
            self._recorded(self._session.finalize_cli)

    def _capture(
        self,
        action: Action,
        messages: Sequence[TraceMessage],
        call: Callable[[], _T],
        *,
        usage: Usage | None = None,
        cost_usd: float | None = None,
    ) -> _T:
        """Record the one real Session action produced by *call*, even on failure."""
        with self._lock:
            self._check_open()
            if self._results:
                raise DeepGymError('The episode was already scored; open a new trace to act')
            if self._initial is None or self._session.done:
                raise DeepGymError('The episode is not running; call start() or open a new trace')
            trajectory = self._session.trajectory
            applied_before = len(trajectory.steps)
            record = {
                'index': len(self._steps) + 1,
                'action': action.model_copy(deep=True),
                'messages': tuple(messages),
                'timestamp': datetime.now(timezone.utc),
                'usage': usage,
                'cost_usd': cost_usd,
            }
            # Refuse a step that can't be recorded before acting: an action taken is recorded.
            TraceStep(**record, duration_ms=0)
            start = time.perf_counter()
            try:
                result = call()
            except BaseException as exc:
                if isinstance(exc, CliExecutionError):
                    self._agent_version(exc.cli_version)
                # Only the session knows whether a failed operation changed the sandbox.
                applied = len(trajectory.steps) > applied_before
                observation = trajectory.final_observation if applied else None
                if applied:
                    record['action'] = trajectory.steps[-1][1].model_copy(deep=True)
                self._add_step(
                    TraceStep(
                        **record,
                        applied=applied,
                        observation=observation and observation.model_copy(deep=True),
                        error=_describe(exc),
                        duration_ms=_elapsed_ms(start),
                    )
                )
                if self._session.done:  # the failure ended the episode: the trace says so
                    self._error = _describe(exc)
                raise
            record['action'] = trajectory.steps[-1][1].model_copy(deep=True)
            if trajectory.harbor != self._provenance.harbor:
                self._provenance = self._provenance.model_copy(update={'harbor': trajectory.harbor})
                self._write({'event': 'harbor', 'conditions': trajectory.harbor})
            if isinstance(result, CliExecution) and result.cli_version is not None:
                self._agent_version(result.cli_version)
            observation = (
                result.observation
                if isinstance(result, StepResult)
                else trajectory.final_observation
            )
            assert observation is not None
            self._add_step(
                TraceStep(
                    **record,
                    **(
                        self._step_score(trajectory.step_rewards[-1])
                        if self._env.step_verifier_code
                        else {}
                    ),
                    observation=observation.model_copy(deep=True),
                    duration_ms=_elapsed_ms(start),
                )
            )
            return result

    def _agent_version(self, version: str | None) -> None:
        if version is not None:
            self._provenance = self._provenance.model_copy(
                update={'agent': self._provenance.agent.model_copy(update={'version': version})}
            )
            self._write({'event': 'agent_version', 'version': version})

    def score(self) -> RunResult:
        """Run the final verifier and record its result.

        Calling it again grades the same final state again. Every result is kept: the
        last is the trace's verdict, the others its ``prior_results``. The agent's final
        reply is recorded before each grade (see :attr:`Trace.final_reply`), so the trace
        has it even when the grade fails. A desktop episode's changed files are recorded
        before its first grade (see :attr:`Trace.files_changed`).

        Raises:
            DeepGymError: If the trace is closed or the episode never started.
            VerifierError: As :meth:`Session.score`; the error is recorded first.
        """
        with self._lock:
            self._check_open()
            if self._initial is None:
                raise DeepGymError('The episode never started; call start() first')
            self._final_reply = self._session.final_reply
            self._write({'event': 'final_reply', 'text': self._final_reply})
            self._compare_files()
            result = self._recorded(self._session.score)
            self._results.append(result.model_copy(deep=True))
            self._write({'event': 'result', 'result': self._results[-1]})
            return result

    def close(self) -> None:
        """Finish the trace file, if there is one, then close the session. Safe to call twice;
        after a failed sandbox delete, the next call tries the delete again."""
        with self._lock:
            try:
                if self._finished_at is None:
                    self._finished_at = datetime.now(timezone.utc)
                    if self._file is not None:
                        with self._file:
                            finished = self._finished_at.isoformat()
                            event = {'event': 'end', 'error': self._error, 'finished_at': finished}
                            self._write(event)
            finally:
                if not self._session_closed:
                    self._session.close()
                    self._session_closed = True

    def __enter__(self) -> TracedSession:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, *_: object
    ) -> None:
        """Close the trace and session; a failed sandbox delete is logged, never raised over
        the body's outcome (an explicit close() raises it)."""
        if exc is not None and self._error is None:
            self._error = _describe(exc)
        try:
            self.close()
        except SandboxError:
            logger.warning(
                'Could not delete sandbox %s; it may still exist\n%s',
                self._session.sandbox_id,
                error_trace(),
            )

    def _step_score(self, reward: float) -> dict[str, object]:
        """Return the step verifier's output, with *reward* only if that output is a verdict.

        A step verifier that reports its own failure (exit code 2, or an ``error_type``
        that isn't the model's fault) scores 0 in the session, but that 0 judged nothing;
        so does one whose ``error_type`` isn't even a string.
        """
        output = self._session.step_verdict
        error = None if output is None else output.get('error_type')
        judged = (
            output is not None
            and (error is None or isinstance(error, str))
            and is_verdict(output['exit_code'], error)
        )
        return {'reward': reward if judged else None, 'step_verifier': output}

    def _check_open(self) -> None:
        """Refuse to touch the session once the trace is closed."""
        if self._finished_at is not None:
            raise SessionClosedError('The trace is closed; open a new one')

    def _recorded(self, call: Callable[[], _T]) -> _T:
        """Return ``call()``, remembering its error for the trace before re-raising it."""
        try:
            return call()
        except Exception as exc:
            self._error = _describe(exc)
            raise

    def _list_files(self) -> dict[str, FileStat] | None:
        """Return the session's files, or None once the trace says why it has no listing.

        A listing is extra to the episode, so nothing it raises may fail :meth:`start` or
        :meth:`score` or change the result: a provider's own error, which is no
        DeepGymError, is recorded like any other.
        """
        try:
            return self._session.list_files()
        except Exception as exc:
            self._files_unlisted = _describe(exc)
            self._write({'event': 'files_unlisted', 'reason': self._files_unlisted})
            return None

    def _compare_files(self) -> None:
        """Record which files changed since :meth:`start` listed them. Only the first call
        compares: later grades judge the same final state."""
        before, self._files_before = self._files_before, None
        if before is None:
            return
        after = self._list_files()
        if after is not None:
            self._files_changed = changed_files(before, after)
            self._write({'event': 'files_changed', 'files': self._files_changed})

    def _add_step(self, step: TraceStep) -> None:
        self._steps.append(step)
        self._write({'event': 'step', 'step': step})

    def _open(self) -> TextIO:
        """Return the trace file, creating it with its start event on first use.

        The file is created exclusively, so a trace never overwrites another.
        """
        if self._file is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._file = self.path.open('x', encoding='utf-8')
            self._write({
                'event': 'start',
                'schema_version': TRACE_SCHEMA_VERSION,
                'trace_id': self.trace_id,
                'task': self._env.task,
                'provenance': self._provenance,
            })  # fmt: skip
        return self._file

    def _write(self, event: dict[str, object]) -> None:
        """Append *event* to the trace file, redacted (see :func:`redacted_event`), and
        flush it. Every event goes through here."""
        file = self._open()
        # ponytail: flush, not fsync: survives a crash or kill, not a power cut.
        file.write(json_text(redacted_event(event, self._scrub)) + '\n')
        file.flush()


def load_trace(path: Path) -> Trace:
    """Rebuild a trace from its event file.

    A record cut short by a crash (bytes after the last newline) is dropped; a trace
    that never reached ``end`` gets an error saying so.

    Args:
        path: A file written by :class:`TracedSession`.

    Returns:
        The trace, incomplete if it was never scored.

    Raises:
        DeepGymError: If the file isn't a trace or a complete record is corrupt.
        pydantic.ValidationError: If a record doesn't match the trace schema.
    """
    head, data, records = _read_records(path)
    return _trace_from(head, [_parse(path, data[record]) for record in records], str(path))


def redact_trace(trace: Trace, hidden: Collection[Found] = ()) -> Trace:
    """Return *trace* as :func:`write_trace` writes it: redacted (see
    :func:`~deepgym.traces.redacted.redacted_event`), event by event in that order, so a
    value found in one is hidden in every later one, as *hidden* (what the episode's CLI
    runs hid, see ``Trajectory.hidden``) is in all of them."""
    head, *rest = _redacted_events(trace, hidden)
    return _trace_from(head, rest, trace.trace_id)


def _trace_from(head: dict, rest: list[object], source: str) -> Trace:
    """The trace a start record *head* and the records after it hold."""
    fields = {key: head[key] for key in ('schema_version', 'trace_id', 'task', 'provenance')}
    fields['error'] = UNFINISHED
    steps = []
    results = []
    messages = []
    unattached = []
    for event in rest:
        match event.get('event') if isinstance(event, dict) else None:
            case 'reset':
                fields['initial_observation'] = event['observation']
            case 'step':
                steps.append(event['step'])
            case 'agent_version':
                fields['provenance']['agent']['version'] = event['version']
            case 'harbor':
                fields['provenance']['harbor'] = event['conditions']
            case 'served_models':
                fields['provenance']['agent']['served_models'] = event['models']
            case 'result':
                results.append(event['result'])
            case 'final_reply':
                fields['final_reply'] = event['text']
            case 'messages':
                messages += event['messages']
            case 'usage':
                record = _UsageEvent.model_validate(event)
                unattached.append((record.usage, record.cost_usd))
            case 'usage_incomplete':
                fields['usage_complete'] = False
            case 'files_changed':
                fields['files_changed'] = event['files']
            case 'files_unlisted':
                fields['files_unlisted'] = event['reason']
            case 'end':
                fields['error'] = event['error']
                fields['finished_at'] = event['finished_at']
            case other:
                raise DeepGymError(f'{source}: unknown trace event {other!r}')
    if results:
        fields['result'], fields['prior_results'] = results[-1], results[:-1]
    fields['unattached_usage'], fields['unattached_cost_usd'] = sum_usage(unattached)
    return Trace.model_validate({**fields, 'steps': steps, 'unattached_messages': messages})


def read_summary(path: Path) -> TraceSummary:
    """Read a trace's provenance, how far it got and its verdict without parsing its steps.

    Step and reset records hold the screenshots, token ids and logprobs, so they are
    told apart by their first bytes (as :class:`TracedSession` writes them) and only
    counted; every other record is read as :func:`load_trace` reads it. A CLI run's step
    holds no screenshot: while each step is one, its record is parsed up to its observation,
    for the turns its events hold (:attr:`TraceSummary.cli_turns`). One that does not parse up
    to there, or whose action does not validate, is counted as any step is, and the trace then
    has no turns.

    Args:
        path: A file written by :class:`TracedSession`.

    Returns:
        The trace's summary, without a result if it was never scored.

    Raises:
        DeepGymError: If the file isn't a trace or a record it parses is corrupt.
        pydantic.ValidationError: If a record doesn't match the trace schema.
    """
    head, data, records = _read_records(path)
    provenance = head['provenance']
    grades = 0
    turns: list[int | None] = []  # how many each step holds, None for one that is no CLI run
    started = False
    result = None
    end = {'error': UNFINISHED, 'finished_at': None}
    for record in records:
        if data.startswith(_STEP_RECORD, record.start):
            turns.append(None if None in turns else _record_turns(data, record))
            continue
        if data.startswith(_RESET_RECORD, record.start):
            started = True
            continue
        event = _parse(path, data[record])
        match event.get('event') if isinstance(event, dict) else None:
            case 'step':
                turns.append(_step_turns(event['step']))
            case 'reset':
                started = True
            case (
                'messages'
                | 'usage'
                | 'usage_incomplete'
                | 'final_reply'
                | 'files_changed'
                | 'files_unlisted'
            ):
                pass
            case 'agent_version':
                provenance['agent']['version'] = event['version']
            case 'harbor':
                provenance['harbor'] = event['conditions']
            case 'served_models':
                provenance['agent']['served_models'] = event['models']
            case 'result':
                result = event['result']
                grades += 1
            case 'end':
                end = event
            case other:
                raise DeepGymError(f'{path}: unknown trace event {other!r}')
    return TraceSummary.model_validate({
        'trace_id': head['trace_id'],
        'provenance': provenance,
        'steps': len(turns),
        'cli_turns': sum(turns) if turns and None not in turns else None,
        'result': result,
        'regrades': max(grades - 1, 0),
        'started': started,
        'error': end['error'],
        'finished_at': end['finished_at'],
    })  # fmt: skip


def _record_turns(data: bytes, record: slice) -> int | None:
    """How many turns the step record at *record* in *data* holds (see :func:`_step_turns`).
    Only a CLI run's (:data:`_CLI_STEP_RECORD`) is parsed; one that does not parse has none."""
    if not _CLI_STEP_RECORD.match(data, record.start):
        return None
    try:
        cut = data.index(_OBSERVATION, record.start, record.stop)
        # This closes the step and the record. Cut at such a key inside an event, more is
        # still open, so the text does not parse.
        parsed = from_json(b''.join((memoryview(data)[record.start : cut], b'}}')))
    except ValueError:  # that, or JSON only the json module reads, such as half a character
        try:
            parsed = read_json(data[record])
        except ValueError:  # corrupt: counted with no turns, as an unparsed step record is
            return None
    return _step_turns(parsed['step'])


def _step_turns(step: object) -> int | None:
    """How many turns *step*, a step record's, holds; None when it is no CLI run, or its action
    does not validate."""
    action = step.get('action') if isinstance(step, dict) else None
    if not isinstance(action, dict) or action.get('action_type') != 'cli':
        return None
    try:
        return count_turns(Action.model_validate(action).events)
    except ValidationError:  # counted with no turns, as an unparsed step record is
        return None


def _read_records(path: Path) -> tuple[dict, bytes, Iterator[slice]]:
    """Return a trace file's start event, its bytes, and where its other complete records are
    in them: one can be nearly the whole file, so none is copied before it is read.

    A record cut short by a crash (bytes after the last newline) is dropped.

    Raises:
        DeepGymError: If the file isn't a trace or its start record is corrupt.
    """
    # Split bytes, not text: a crash can cut the last record inside a UTF-8 character.
    data = path.read_bytes()
    records = _complete_records(data)
    first = next(records, None)
    head = None if first is None else _parse(path, data[first])
    if not _is_start(head):
        raise DeepGymError(f'{path} is not a deepgym trace file')
    return head, data, records


def _complete_records(data: bytes) -> Iterator[slice]:
    """Where each record that ends in a newline is in *data*, without that newline."""
    start = 0
    while (end := data.find(b'\n', start)) >= 0:
        yield slice(start, end)
        start = end + 1


def _parse(path: Path, record: bytes) -> object:
    """Parse one complete record of the trace file at *path*."""
    try:
        return read_json(record)
    # JSONDecodeError or UnicodeDecodeError, or nested deeper than json can read.
    except ValueError as exc:
        raise DeepGymError(f'{path}: corrupt trace record: {exc}') from exc


def write_trace(trace: Trace, path: Path | None = None) -> Path:
    """Write an episode recorded some other way as a trace file, the inverse of load_trace.

    For an attempt with no live session to capture, such as one single-turn reply;
    :class:`TracedSession` writes a session's trace as it runs. The file is redacted as
    TracedSession's is (see :func:`redacted_event`), so loading it back gives *trace* with
    the values that look like credentials replaced.

    Args:
        trace: The finished trace.
        path: Where to write it; default ``traces_dir() / '<trace_id>.jsonl'``.

    Returns:
        The path written.

    Raises:
        FileExistsError: If the file already exists; a trace never overwrites another.
    """
    path = path or traces_dir() / f'{trace.trace_id}.jsonl'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as file:
        file.writelines(json_text(record) + '\n' for record in _redacted_events(trace))
    return path


def _redacted_events(trace: Trace, hidden: Collection[Found] = ()) -> list[dict]:
    """*trace*'s events in the order :func:`write_trace` writes them, each redacted (see
    :func:`~deepgym.traces.redacted.redacted_event`) with *hidden* and the values found
    before it."""
    scrub = redactor(hidden, carry=True)
    head = trace.model_dump(include={'schema_version', 'trace_id', 'task', 'provenance'})
    reset = () if trace.initial_observation is None else (trace.initial_observation,)
    final_reply = () if trace.final_reply is None else (trace.final_reply,)
    grades = () if trace.result is None else (*trace.prior_results, trace.result)
    usage = trace.unattached_usage
    unattached = (
        () if usage is None else (_UsageEvent(usage=usage, cost_usd=trace.unattached_cost_usd),)
    )
    closing = trace.unattached_messages
    changed = () if trace.files_changed is None else (trace.files_changed,)
    unlisted = () if trace.files_unlisted is None else (trace.files_unlisted,)
    events = [
        {'event': 'start', **head},
        *({'event': 'reset', 'observation': observation} for observation in reset),
        *({'event': 'step', 'step': step} for step in trace.steps),
        *(({'event': 'messages', 'messages': closing},) if closing else ()),
        *({'event': 'usage', **record.model_dump()} for record in unattached),
        *(() if trace.usage_complete else ({'event': 'usage_incomplete'},)),
        *({'event': 'final_reply', 'text': reply} for reply in final_reply),
        *({'event': 'files_changed', 'files': files} for files in changed),
        *({'event': 'files_unlisted', 'reason': reason} for reason in unlisted),
        *({'event': 'result', 'result': result} for result in grades),
        {'event': 'end', 'error': trace.error, 'finished_at': trace.finished_at},
    ]
    return [redacted_event(event, scrub) for event in events]


def is_trace_file(path: Path) -> bool:
    """Whether *path* begins with a trace's ``start`` event, as no export or other JSONL does."""
    with path.open('rb') as file:
        first = file.readline()
    try:
        return _is_start(read_json(first))
    except ValueError:  # as _parse: not JSON, or nested too deep to read
        return False


def _is_start(event: object) -> bool:
    return isinstance(event, dict) and event.get('event') == 'start'


def _describe(exc: BaseException) -> str:
    return f'{type(exc).__name__}: {exc}'


def _elapsed_ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000
