"""What ``deepgym build`` records about one build, and how a build ends.

The builder writes a :class:`BuildRecord` as it runs and the DeepGym UI reads it. The files
are in :mod:`deepgym.factory.build_store`.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal, get_args

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from deepgym import cli_interrupt
from deepgym.factory.builder_gate import GateNotRunError
from deepgym.factory.builder_sandbox import AgentName
from deepgym.json_redaction import redact_json
from deepgym.json_walk import KeyPath
from deepgym.process_groups import EXIT_INTERRUPTED
from deepgym.qa.report import QAReport, QAStatus
from deepgym.redaction import Scrub

BUILD_ID_PATTERN = r'^[0-9a-f]{32}$'
"""What a build's id is: 32 lowercase hex digits. It names the build's files."""

BuildStatus = Literal[
    'running',
    'gate_passed',
    'gate_failed',
    'gate_inconclusive',
    'gate_not_run',
    'agent_crashed',
    'agent_stopped',
    'interrupted',
]
"""running: the agent is writing or the gate is checking. gate_passed, gate_failed and
gate_inconclusive: what the gate said about the one gym the agent left; gate_failed is also
any error in reading, copying or checking that gym, which the agent left so, and then the
gate has no report. gate_not_run: the QA runner failed before the gate reported
(:class:`~deepgym.factory.builder_gate.GateNotRunError`), such as a QA backend that could
not start; ``error`` says why, and there is no verdict. agent_crashed: the agent's CLI
failed, or the build did before it started one. agent_stopped: the session ended without an error
and left no gym to check, or several; ``error`` holds the agent's reason. interrupted: the build
was stopped before the gate reported."""

BUILD_STATUSES: tuple[BuildStatus, ...] = get_args(BuildStatus)

_GATE_STATUS: dict[QAStatus, BuildStatus] = {
    'pass': 'gate_passed',
    'fail': 'gate_failed',
    'inconclusive': 'gate_inconclusive',
    'skip': 'gate_inconclusive',
}

_WRITTEN = frozenset({'error', 'gym', 'gym_path', 'report'})
"""The fields of a record the agent, the gate or an error wrote: the gym's name and the path
that names it, the gate's report and the error that ended the build."""


def _written(path: KeyPath) -> bool:
    """Whether the string at *path* in a record's JSON is in :data:`_WRITTEN`, but for a
    status or the time of the gate's report, which DeepGym sets."""
    return path[0] in _WRITTEN and path[-1] not in ('status', 'created_at')


def build_exit_code(report: QAReport) -> int:
    """Return what ``deepgym build`` exits with for the gate's *report*: 0 on a pass, 1 on a failure
    and 2 when the gate could not decide."""
    return {'pass': 0, 'fail': 1}.get(report.status, 2)


def error_exit_code(error: BaseException) -> int:
    """Return what ``deepgym build`` exits with for the *error* that ended it: 1 only if it says
    that the gym is bad."""
    return 1 if isinstance(error, BadGymError) else 2


class NoGymError(ValueError):
    """The agent's CLI ended without one gym that the gate can take. *following* is what the build
    prints after it."""

    status: BuildStatus = 'agent_crashed'

    def __init__(self, message: str, following: str) -> None:
        super().__init__(message)
        self.following = following


class AgentStoppedError(NoGymError):
    """The session ended without an error and without one gym, for the reason in the message."""

    status = 'agent_stopped'


class BadGymError(NoGymError):
    """The gate cannot judge the one gym that the agent left, and the gym is why: it holds a link,
    say, or its verifier stops the sandbox."""

    status = 'gate_failed'


class BuildRecord(BaseModel):
    """What the builder stores about one build."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(pattern=BUILD_ID_PATTERN)
    source: str
    """The resolved source as the authoring trace stores it: a URL without its query and
    fragment, and no value that looks like a credential. For a *repair* it is the gym's folder."""
    source_redacted: bool
    """True when *source* is not the one that was typed, so it cannot start the build again."""
    agent: AgentName
    headless: bool
    mode: str
    unsafe_local_qa: bool
    repair: bool = False
    """True when the agent repaired a gym in a copy, and wrote none from a source."""
    request: str | None = None
    """The file in the build's own folder that keeps the words given as ``--request``, if any."""
    request_file: str | None = None
    """The person's own file that those words came from, if they gave one."""
    image: str | None = None
    """The image that the gym runs in, given as ``--image`` or in ``DEEPGYM_CONTAINER_IMAGE``."""
    source_commit: str | None = None
    """The commit that the Git repository of the source was at as the build began, if it has one."""
    guide: str
    """The file at the top of the workspace that the builder wrote for the agent."""
    workspace: str
    started_at: AwareDatetime
    """With its zone, as *finished_at* is: builds are put in order by it."""
    status: BuildStatus = 'running'
    finished_at: AwareDatetime | None = None
    exit_code: int | None = None
    error: str | None = None
    gym: str | None = None
    """The one folder under ``envs/``, once the agent has exited and left exactly one."""
    gym_path: str | None = None
    """The copy of the gym beside the workspace: what the gate checks and the build delivers."""
    environment_sha256: str | None = None
    """The hash a run or a trace of the delivered gym carries, taken once the gate was done."""
    trace_id: str | None = None
    report: QAReport | None = None

    @property
    def where(self) -> list[str]:
        """The ``deepgym build`` arguments that say where this build ran verifiers."""
        return ['--mode', self.mode, *(['--unsafe-local-qa'] if self.unsafe_local_qa else [])]

    @property
    def where_for_qa(self) -> list[str]:
        """The same for ``deepgym qa``, which is local unless told otherwise."""
        return [] if self.mode == 'local' else ['--mode', self.mode]

    def arguments(self, *, headless: bool) -> list[str]:
        """Return the ``deepgym`` arguments that start this build again.

        ``--out`` is left out: it has to name a folder that does not exist yet.
        """
        flags = [*(['--headless'] if headless else []), *self.where]
        if self.request:
            flags += ['--request', self.request]
        if self.image:
            flags += ['--image', self.image]
        source = ['--repair', self.source] if self.repair else [self.source]
        return ['build', *source, '--agent', self.agent, *flags]

    def goes_on(self) -> BuildRecord:
        """Return this record of a build that has ended as one that runs again."""
        ended = ('finished_at', 'exit_code', 'error', 'gym')
        return self.model_copy(update={'status': 'running', **dict.fromkeys(ended)})

    def gated(self, report: QAReport, environment_sha256: str | None, at: datetime) -> BuildRecord:
        """Return this record ended by the gate's *report* on the gym with that hash."""
        ending = {
            'status': _GATE_STATUS[report.status],
            'exit_code': build_exit_code(report),
            'report': report,
            'environment_sha256': environment_sha256,
        }
        return self.model_copy(update={'finished_at': at, **ending})

    def stopped(self, error: BaseException, at: datetime) -> BuildRecord:
        """Return this record ended by *error*: Ctrl-C, or what ``Error: ...`` prints.

        A record the gate already ended keeps the gate's status and report; only its exit
        code and error change.
        """
        if cli_interrupt.caused(error):
            ending = {'status': 'interrupted', 'exit_code': EXIT_INTERRUPTED}
        else:
            ending = {
                'status': self._error_status(error),
                'exit_code': error_exit_code(error),
                'error': str(error),
            }
        if self.report is not None:
            ending['status'] = self.status
        return self.model_copy(update={'finished_at': at, **ending})

    def redacted(self, scrub: Scrub) -> BuildRecord:
        """Return this record as its file keeps it: what the agent, the gate or an error wrote
        (see :data:`_WRITTEN`) redacted by *scrub*, the build's own, read as one stream. The
        rest stays whole: DeepGym's values and the person's, such as what a rerun reads."""
        stored = self.model_dump(mode='json')
        (clean,) = redact_json([stored], scrub, texts=_written, keys=lambda _path: False)
        return BuildRecord.model_validate(clean)

    def _error_status(self, error: BaseException) -> BuildStatus:
        """The status of a build *error* ended before the gate reported."""
        if self.gym is None:
            return error.status if isinstance(error, NoGymError) else 'agent_crashed'
        # After it did, only the QA runner failing is no verdict: anything else is the gym's.
        return 'gate_not_run' if isinstance(error, GateNotRunError) else 'gate_failed'
