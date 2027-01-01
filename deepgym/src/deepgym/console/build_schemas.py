"""What the ``/builds`` routes answer with: one ``deepgym build`` as the Builds pages show it."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, JsonValue

from deepgym.factory.build_record import BuildStatus
from deepgym.factory.builder_sandbox import AgentName
from deepgym.qa.report import QACheck, QAStatus


class BuildSummary(BaseModel):
    """One build in the list."""

    id: str
    source: str
    """The resolved source: a local path, or a URL without its query and fragment."""
    agent: AgentName
    headless: bool
    status: BuildStatus
    gym: str | None
    """The folder name under ``envs/``, once the agent has exited and left exactly one,
    redacted as the record keeps it. A repair has it from the start."""
    started_at: datetime
    finished_at: datetime | None
    """None while the build runs, and for one that was stopped without a chance to write it."""


class BuildPage(BaseModel):
    """A page of builds, newest first."""

    builds: list[BuildSummary]
    total: int
    """Builds that match the status filter, on every page."""
    counts: dict[BuildStatus, int]
    """Builds per status whatever the filter and the page: every status is a key."""


class BuildFile(BaseModel):
    """A file the agent left in the workspace."""

    path: str
    """Relative to the workspace, with forward slashes."""
    bytes: int


class BuildFileContent(BuildFile):
    """One workspace file, whole."""

    text: str | None
    """None when the file is not UTF-8 text."""


class BuildSession(BaseModel):
    """What the agent CLI printed in a headless build."""

    trace_id: str | None
    """The authoring trace, once the agent has exited and it could be stored."""
    events: list[dict[str, JsonValue]]
    """Every stdout line so far, in order: a JSON object as it is, any other line as
    ``{'stdout': line}``."""


class BuildGate(BaseModel):
    """The gate's report on the gym a build delivered."""

    status: QAStatus
    checks: list[QACheck]
    """The report's checks as ``GET /api/qa`` sends them, each with its ``score``: a page
    groups them by the same rule as the QA pages."""
    mode: str
    """The QA backend, from the build's ``--mode``."""
    checked_at: datetime
    environment_sha256: str | None
    """The hash a run or a trace of the delivered gym carries; None if it could not be loaded."""


class BuildDetail(BuildSummary):
    """One build, with its session, its files and its gate report."""

    command: str
    """A command line that starts the same build, without ``--out``."""
    go_on_command: str | None
    """A command line that goes on with a build that ended early: ``deepgym build --resume``, or
    ``deepgym qa`` if only the check of its gym is missing. None if there is none."""
    workspace: str
    gym_path: str | None
    """The copy of the gym the gate checked: the path ``deepgym build`` prints after ``Gym:``,
    redacted as the record keeps it."""
    exit_code: int | None
    error: str | None
    """Why there is no gate report, in the words ``deepgym build`` printed after ``Error:``,
    redacted as the record keeps it."""
    environment: str | None = None
    """What the Environments page opens the gym by. Always None for now: that page opens a
    registered name, and a delivered gym is a folder (*gym_path*) no registry holds."""
    session: BuildSession | None
    """None for a build that was not headless: its agent ran in a terminal."""
    files: list[BuildFile]
    gate: BuildGate | None
