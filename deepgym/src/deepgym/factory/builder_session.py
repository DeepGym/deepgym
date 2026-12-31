"""A headless authoring session: what the agent CLI prints, kept as events.

The events go into the build record line by line while the CLI runs, and into the console
as one authoring trace once it has exited.
"""

from __future__ import annotations

import shlex
import sqlite3
import subprocess
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from uuid import uuid4

from pydantic import JsonValue

from deepgym import __version__
from deepgym.console import record_episode
from deepgym.factory.build_store import BuildLog, session_events
from deepgym.json_redaction import redact_json
from deepgym.models import Action, MultiTurnEnvironment, Observation
from deepgym.qa.evidence import printable, shown
from deepgym.redaction import Scrub
from deepgym.traces import AgentMeta, EnvFingerprint, Provenance, Trace, TraceStep
from deepgym.traces.checkout import deepgym_checkout
from deepgym.traces.cli_turns import cli_turns

REFUSED = 'authentication_failed'
"""What Claude Code names as the ``error`` of a message of its own, and of each try before it, when
the model API refuses its login."""


def is_refusal(event: Mapping[str, JsonValue]) -> bool:
    """Whether *event* says that the model API refused Claude Code's login: a try, the message
    after it, or the result of a session that ends with it."""
    return event.get('error') == REFUSED or event.get('api_error_status') in (401, 403)


def own_error(events: Sequence[Mapping[str, JsonValue]]) -> str:
    """Why the session failed in the CLI's own words, '' if it gives no reason: Claude Code's are in
    its result, Codex's in the event of the failed turn."""
    for event in reversed(events):
        if event.get('type') == 'result' and event.get('is_error') is True:
            return str(event.get('result') or '')
        if event.get('type') == 'turn.failed' and isinstance(error := event.get('error'), dict):
            return str(error.get('message') or '')
    return ''


class Session:
    """Keep what a headless agent CLI prints: in the build record, then as a trace too."""

    def __init__(
        self, log: BuildLog, scrub: Scrub, earlier: Sequence[dict[str, JsonValue]] = ()
    ) -> None:
        self._log = log
        self._scrub = scrub
        self._earlier = earlier
        """What it printed before the build was stopped, if it goes on now."""
        self.last_words = ''
        """The agent's last message, as :func:`shown` makes it, once :meth:`store` has it:
        '' before, and if it wrote none."""
        self.error = ''
        """Why the CLI says that the session failed, made like :attr:`last_words`."""
        self._model = ''

    def line(self, line: str) -> None:
        """Append one stdout line's event to the build record as it arrives.

        This runs on the thread that drains the CLI's stdout. If it raised, that thread
        would end, the pipe would fill and the CLI would block, so a line it cannot keep is
        said on stderr and left to :meth:`store`.
        """
        # ponytail: a line is redacted on its own, so a credential printed over two lines,
        # or one only another line shows to be a credential, stays in the record until the
        # CLI exits and store() redacts the stream as one. Redact a window of lines here if
        # that gap ever matters.
        try:
            # A refused login waits for store(): the session can go on with a new one.
            events = [event for event in session_events(line) if not is_refusal(event)]
            for event in redact_json(events, self._scrub):
                self._log.event(event)
                self._name_model(event)
        except Exception as exc:
            self._log.failed(exc)

    def _name_model(self, event: JsonValue) -> None:
        """Say once which model writes the gym, as Claude Code's first event names it."""
        if self._model or not isinstance(event, dict) or event.get('subtype') != 'init':
            return
        if isinstance(model := event.get('model'), str) and model:
            self._model = printable(model)
            print(
                f'Model: {self._model}, the default for your login or key. A build takes no model '
                'from your settings.',
                flush=True,
            )

    def store(
        self,
        result: subprocess.CompletedProcess[str],
        started: datetime,
        prompt: str,
        source: str,
        guide: str,
    ) -> None:
        """Keep the whole stream, redacted as one, as the build's session and its trace.

        Every stdout event becomes one ungraded CLI action for console replay. A trace that
        cannot be stored is said on stderr and the build goes on.
        """
        record = self._log.record
        task, shown_source, workspace = self._scrub([prompt, source, record.workspace])
        env = MultiTurnEnvironment(name='gym-builder', task=task, files={record.guide: guide})
        initial = Observation(
            step=0, content=task, metadata={'source': shown_source, 'workspace': workspace}
        )
        try:
            events = redact_json([*self._earlier, *session_events(result.stdout)], self._scrub)
            new = events[len(self._earlier) :]
            said = [turn.text for turn in cli_turns(new) if turn.kind in ('said', 'reply')]
            self.last_words = shown(''.join(said[-1:]), self._scrub)
            self.error = shown(own_error(new), self._scrub)
            self._log.session(events)
            trace = self._trace(env, initial, result, events, started)
            record_episode(trace)
        except (OSError, ValueError, sqlite3.Error) as exc:
            print(f'Authoring trace could not be recorded: {exc}', file=sys.stderr)
            return
        print(f'Authoring trace: {trace.trace_id}')
        self._log.update(trace_id=trace.trace_id)

    def _trace(
        self,
        env: MultiTurnEnvironment,
        initial: Observation,
        result: subprocess.CompletedProcess[str],
        events: list[JsonValue],
        started: datetime,
    ) -> Trace:
        agent = self._log.record.agent
        commit, dirty = deepgym_checkout()
        finished = datetime.now(timezone.utc)
        outcome = f'{agent} exited with code {result.returncode}'
        return Trace(
            trace_id=uuid4().hex,
            task=env.task,
            provenance=Provenance(
                env=EnvFingerprint.of(env),
                agent=AgentMeta(name=agent),
                provider='local',
                deepgym_version=__version__,
                deepgym_commit=commit,
                deepgym_dirty=dirty,
                started_at=started,
            ),
            initial_observation=initial,
            steps=(
                TraceStep(
                    index=1,
                    action=Action(
                        action_type='cli',
                        content=shlex.join(self._scrub(result.args)),
                        events=events,
                    ),
                    observation=Observation(step=1, done=True, content=outcome),
                    timestamp=started,
                    duration_ms=(finished - started).total_seconds() * 1000,
                ),
            ),
            finished_at=finished,
            usage_complete=False,
            error=outcome if result.returncode else None,
        )
