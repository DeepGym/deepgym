"""Request and response models for the console API."""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from typing import Annotated, Literal, get_args

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    computed_field,
    model_validator,
)

from deepgym.agents.base import TerminationReason, TokenPrices
from deepgym.dataset import DatasetCounts, DatasetManifest, DatasetSpec
from deepgym.dataset.manifest import MAX_FOLDER_BYTES
from deepgym.labels import SQLITE_MAX_INT, Label, LabelSource, LabelType, Name, TargetKind
from deepgym.models import Action, ActionType, RunResult, Trajectory
from deepgym.qa.trace_checks import TraceCheck, TraceFinding
from deepgym.review_queues import ReviewLabel
from deepgym.sandboxes.cli import RunningSandbox
from deepgym.scanners import RuleScanner, ScanReport
from deepgym.traces import Trace, Usage
from deepgym.traces.cli_turns import CliTurn, trace_turns
from deepgym.traces.export import ExportFormat
from deepgym.traces.schema import Usd

RunMode = Literal['local', 'daytona', 'auto', 'apple', 'docker', 'modal', 'e2b']
RunStatus = Literal['queued', 'running', 'completed', 'failed']
EnvKind = Literal['single-turn', 'multi-turn', 'computer-use']
EpisodeVerdict = Literal['passed', 'failed', 'no_verdict', 'unscored']
"""An episode's verdict: judged a pass or a failure, no verdict (the verifier or sandbox
failed instead of judging), or unscored (recorded without a result)."""
LocalProvider = Literal['apple', 'docker']
SolverKind = Literal['model', 'reference', 'pasted']
AgentKind = Literal[
    'anthropic-completion',
    'openai-completion',
    'anthropic-tool',
    'openai-tool',
    'claude-code',
    'codex',
    'anthropic-computer',
    'openai-computer',
]
ModelProvider = Literal['anthropic', 'openai']
JobStatus = Literal['queued', 'running', 'cancelling', 'cancelled', 'completed']
EpisodeStatus = Literal['queued', 'running', 'completed', 'failed', 'cancelled']

CLI_AGENTS: frozenset[AgentKind] = frozenset({'claude-code', 'codex'})
"""Agents that run a CLI in the sandbox: each episode needs an explicit wall-clock deadline,
and the model's commands can read the provider key."""
JobLimit = Literal['max_turns', 'max_cost_usd']
"""A limit a job can set on each of its episodes, named as its :class:`JobCreate` field."""
_TURNS_AND_SPEND: tuple[JobLimit, ...] = get_args(JobLimit)
AGENT_LIMITS: dict[AgentKind, tuple[JobLimit, ...]] = {
    'anthropic-completion': (),
    'openai-completion': (),
    'anthropic-tool': _TURNS_AND_SPEND,
    'openai-tool': _TURNS_AND_SPEND,
    'claude-code': _TURNS_AND_SPEND,
    'codex': ('max_turns',),
    'anthropic-computer': _TURNS_AND_SPEND,
    'openai-computer': _TURNS_AND_SPEND,
}
"""The limits each agent takes. One that asks the model once takes none: there is no second
call to stop. Codex takes no spend limit: it reports what it used only when its task ends,
so ``CodexAgent`` (``agents/cli.py``) refuses one."""
TraceStatus = Literal['complete', 'incomplete']
TraceVerdict = Literal['pass', 'fail', 'no_verdict']
TraceSort = Literal['newest', 'oldest', 'score-high', 'score-low', 'steps', 'longest']
"""An order of the trace list: by start time, by score either way, by most steps, or by
longest run."""
AttemptStatus = Literal[RunStatus, 'incomplete']
"""How far an attempt got. A solution run has its run status. A trace is completed once its
episode has a final result, judged or not, and incomplete before: a trace does not say
whether its episode is still running or stopped for good."""


class EnvironmentSummary(BaseModel):
    """One registry entry, as listed in the environments table."""

    id: str
    """Name to pass to load_environment, e.g. 'coin_change' or 'cyber/web_path_traversal_toy'."""

    name: str
    """Its title, for people: the registry entry's name, or the id when it has none."""

    recorded_names: list[str]
    """The names records use for it: the id, then its folder (the id's last part, which a
    trace records) unless another environment has that name too, as its id or its folder.
    A record with one of these names is read as this environment's, and shown under
    ``name``."""

    kind: EnvKind
    type: str
    difficulty: str
    domain: str
    family: str = ''
    tags: list[str] = Field(default_factory=list)
    variants: int = 1


class EnvironmentDetail(EnvironmentSummary):
    """An environment with its task, verifier source, reference solution and the hashes of
    its files as they are now."""

    variant: int = 0
    task: str
    verifier: str
    """The verifier source; a multi-turn or computer-use env's final verifier."""

    reference: str | None = None
    """A single-turn env's reference solution."""

    reference_actions: list[Action] | None = None
    """A multi-turn or computer-use env's scripted episode that should score 1.0."""

    allowed_actions: list[ActionType] = Field(default_factory=list)
    """Action types a multi-turn or computer-use env's agent may take; empty for single-turn."""

    max_steps: int | None = None
    """A multi-turn or computer-use env's step limit; None without one, and for single-turn."""

    metadata: dict[str, object] = Field(default_factory=dict)

    environment_sha256: str | None = None
    """Hash of the whole definition of this variant. This and the four hashes below are the
    ones a trace of it records in ``provenance.env``, made the same way
    (:meth:`deepgym.traces.EnvFingerprint.of`). All five are None when the definition can't
    be hashed (a file in a Harbor task's build folder can't be read, say)."""

    task_sha256: str | None = None
    """Hash of ``task``."""

    verifier_sha256: str | None = None
    """Hash of ``verifier``."""

    step_verifier_sha256: str | None = None
    """None without a step verifier, which a single-turn env never has."""

    reference_sha256: str | None = None
    """Hash of ``reference``; None without one, so for every multi-turn or computer-use env.
    A trace records it only when its caller passed the reference."""


class RunCreate(BaseModel):
    """Start one run per environment, all with the same solution and provider."""

    environments: list[str] = Field(min_length=1, max_length=50)
    mode: RunMode = 'local'
    solution: str | None = None
    """Solution source; None runs each environment's reference solution."""


class RunConfig(BaseModel):
    """What the console allows when starting runs."""

    local_custom_code: bool
    """Whether custom solutions may run on this machine (--allow-local-exec)."""


class RunSpec(BaseModel):
    """What one run executes: an environment and the solution to score against it."""

    model_config = ConfigDict(frozen=True)

    environment: str
    solution: str
    reference: bool
    environment_sha256: str
    """Hash of the environment definition (:func:`deepgym.traces.schema.environment_sha256`)."""


class RunSummary(BaseModel):
    """A run as listed in the runs table."""

    id: str
    group_id: str
    """Shared by runs started together (a small eval)."""

    environment: str
    mode: RunMode
    provider: str
    """Where the run executed: 'local', 'daytona' or a sandbox provider."""

    reference: bool
    status: RunStatus
    score: float | None = None
    passed: bool | None = None
    error_type: str | None = None
    duration_ms: float | None = None
    created_at: str
    finished_at: str | None = None
    environment_sha256: str | None = None
    """Hash of the environment definition the run was scored against; None for runs
    stored before the console recorded it."""

    @computed_field  # type: ignore[prop-decorator]
    @property
    def has_verdict(self) -> bool | None:
        """Whether a verifier judged the run: False once it finished without a verdict (it
        raised, or the verifier or sandbox failed; ``error_type`` says why), so its null
        score is no 0; None while it is queued or running."""
        if self.status in ('queued', 'running'):
            return None
        return self.passed is not None


class RunPage(BaseModel):
    """One page of the runs table, newest first."""

    runs: list[RunSummary]
    total: int
    """Matching runs across every page."""


class RunGroup(BaseModel):
    """A group of runs started together (a small eval), as listed to pick one."""

    group_id: str
    created_at: str
    """When the group was started: the earliest ``created_at`` of its runs."""

    run_count: int
    environments: list[str]
    """Its distinct environments, by name."""


class RunGroupPage(BaseModel):
    """One page of the run groups, newest first."""

    groups: list[RunGroup]
    total: int
    """Groups across every page."""


class RunDetail(RunSummary):
    """A run with its solution, error and full verifier result."""

    solution: str
    error: str | None = None
    result: RunResult | None = None


class RunTotals(BaseModel):
    """Counts and means over a set of runs."""

    runs: int
    finished: int
    """Runs that completed or failed."""

    passed: int
    errors: int
    """Runs with an error_type: they raised, were interrupted, or the verifier reported one."""

    mean_score: float | None = None
    """Mean score of the judged runs; a run without a verdict is left out (it is in
    ``no_verdict_count``), never counted as 0. None before any run was judged."""

    mean_duration_ms: float | None = None

    judged_count: int = 0
    """Finished runs with a verdict (a score)."""

    no_verdict_count: int = 0
    """Finished runs without a verdict: they raised, were interrupted, or the verifier or
    sandbox failed instead of judging them."""

    judged_mean_score: float | None = None
    """The same as ``mean_score``, kept for clients that read it."""

    @computed_field  # type: ignore[prop-decorator]
    @property
    def pass_rate(self) -> float | None:
        """Share of the judged runs that passed; None before any run was judged."""
        return self.passed / self.judged_count if self.judged_count else None


class EnvironmentStats(RunTotals):
    """Totals of one environment's runs."""

    environment: str


class ProviderStats(RunTotals):
    """Totals of the runs that ran on one provider."""

    provider: str


class ErrorTypeCount(BaseModel):
    """How many runs, or episodes of a job, ended with one error_type."""

    error_type: str
    count: int


class RunStats(BaseModel):
    """Aggregates of the runs started in a time window, for the overview and runs pages."""

    hours: int | None
    """Window length in hours; None covers every run."""

    current: RunTotals
    previous: RunTotals | None = None
    """The window of the same length just before, for deltas; None when hours is None."""

    score_bins: list[int]
    """Finished runs per score tenth: [0.0, 0.1), [0.1, 0.2), ..., [0.9, 1.0]."""

    error_types: list[ErrorTypeCount]
    """Most common first."""

    environments: list[EnvironmentStats]
    providers: list[ProviderStats] | None = None
    """The same runs totalled per provider, by name, when asked for with
    ``group_by=provider``; a provider none of them ran on has no row. None when not asked."""


class EpisodeCreate(BaseModel):
    """A finished episode to store for replay."""

    environment: str = ''
    trajectory: Trajectory
    result: RunResult | None = None


class EpisodeSummary(BaseModel):
    """An episode as listed in the episodes table."""

    id: str
    environment: str
    steps: int
    total_reward: float | None
    """The sum of the step rewards. None when no step verifier graded the steps: a session
    writes a placeholder 0.0 for each of them, and their sum is not a reward."""

    score: float | None = None
    """None when the episode was recorded without a result, or its result has no verdict."""

    passed: bool | None = None
    has_verdict: bool | None = None
    """Whether the verifier judged the episode (``RunResult.has_verdict``); None when it was
    recorded without a result."""

    error_type: str | None = None
    """The result's error type; always set when it has no verdict."""

    created_at: str


class EpisodePage(BaseModel):
    """One page of the episodes table, newest first."""

    episodes: list[EpisodeSummary]
    total: int
    """Matching episodes across every page."""

    environments: list[str] = Field(default_factory=list)
    """Every named environment with recorded episodes, whatever the filters, for filtering."""


class Frame(BaseModel):
    """One replay frame: an observation and the action taken from it (none for the last)."""

    index: int
    content: str
    done: bool = False
    metadata: dict[str, object] | None = None
    action: Action | None = None
    reward: float | None = None
    has_screenshot: bool = False


class EpisodeDetail(EpisodeSummary):
    """An episode with every frame (screenshots are served separately), its result and the
    trace it was recorded from."""

    frames: list[Frame]
    result: RunResult | None = None
    trace: Trace | None = None
    """The trace it was recorded from, the copy stored with the episode: each step's
    timestamp, duration, messages, usage, cost and step verifier output, and the provenance.
    ``GET /api/episodes/{id}`` sends each screenshot in it as the URL of the trace route
    that serves it. None for an episode recorded from a bare trajectory, and for one whose
    stored trace doesn't read as a trace (the trace routes list that episode as
    ``unreadable``)."""


class ProviderSandboxes(BaseModel):
    """Live DeepGym sandboxes of one local container CLI."""

    provider: LocalProvider
    available: bool
    error: str | None = None
    sandboxes: list[RunningSandbox] = Field(default_factory=list)


class QARules(BaseModel):
    """The QA rules this build of deepgym checks under."""

    rules_version: int
    """``deepgym.qa.report.QA_RULES_VERSION``. A report whose own ``rules_version`` is
    another number, or None, was not written under these rules."""


class ErrorTypeWords(BaseModel):
    """What one ``error_type`` means. Show ``verdict`` on a record whose ``has_verdict`` is
    true and ``no_verdict`` on one whose ``has_verdict`` is false, so a run nothing judged
    never reads as graded."""

    model_config = ConfigDict(frozen=True)

    verdict: str | None
    """None for an error type that never comes with a verdict: any but a model fault."""
    no_verdict: str
    """``deepgym.glossary.no_verdict_reason``: a model fault without a verdict reads as a
    verifier error, as the per-trace ``no_verdict`` check says."""


class Glossary(BaseModel):
    """Plain words for the names records carry, from the library's own constants."""

    model_config = ConfigDict(frozen=True)

    error_types: dict[str, ErrorTypeWords]
    """By ``error_type``. A name not listed is one a verifier made up: show it as it is."""
    terminations: dict[TerminationReason, str]
    """Why the agent stopped, by ``termination``. They never say whether it was graded."""
    checks: dict[str, str]
    """What each QA check shows, by name: ``deepgym.qa.report.CHECK_WORDS``."""


def _distinct(environments: list[str]) -> list[str]:
    """Reject an environment listed twice in one task set."""
    repeated = sorted(env for env, count in Counter(environments).items() if count > 1)
    if repeated:
        raise ValueError(f'Environments listed more than once: {repeated}')
    return environments


TaskSetName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
TaskSetEnvironments = Annotated[
    list[Annotated[str, StringConstraints(min_length=1)]],
    Field(min_length=1),
    AfterValidator(_distinct),
]
"""Registry environment ids, in the set's order, each once."""


class TaskSetCreate(BaseModel):
    """A new task set: a name and the registry environments it groups, in order."""

    name: TaskSetName
    description: str = ''
    environments: TaskSetEnvironments


class TaskSetUpdate(BaseModel):
    """What to change in a task set; fields left out or null stay as they are."""

    name: TaskSetName | None = None
    description: str | None = None
    environments: TaskSetEnvironments | None = None


class HarborImportCreate(BaseModel):
    """Import the Harbor tasks in a local folder as a new task set."""

    path: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    """A Harbor task folder, or a dataset folder of them, on this machine."""

    name: TaskSetName
    """The task set's name; its tasks are registered as ``<name>/<task folder>``."""

    description: str = ''


class InvalidTask(BaseModel):
    """A task folder left out of an import, and why."""

    folder: str
    error: str


class TaskSet(BaseModel):
    """A named, ordered group of environments to compare solvers on."""

    id: str
    name: str
    description: str
    environments: list[str]
    """Registry environment ids, in the set's order."""

    created_at: str
    updated_at: str


class Solver(BaseModel):
    """Who made attempts: an agent and model from trace provenance, or the console's runs
    of reference or pasted solutions (never a model)."""

    model_config = ConfigDict(frozen=True)

    kind: SolverKind
    agent: str | None = None
    model: str | None = None

    @classmethod
    def of_run(cls, run: RunSummary) -> Solver:
        """Return the solver console run *run* counts for: the reference solution or a
        pasted one."""
        return cls(kind='reference' if run.reference else 'pasted')

    @computed_field  # type: ignore[prop-decorator]
    @property
    def id(self) -> str:
        """Key of this solver, unique among a leaderboard's rows."""
        return json.dumps([self.kind, self.agent, self.model])


class HarborImport(BaseModel):
    """The task set an import created, and the folders it left out."""

    taskset: TaskSet
    invalid: list[InvalidTask]
    """Task folders that are not valid Harbor tasks, in path order."""


class TaskSetSummary(TaskSet):
    """A task set as listed, with its attempts and the model scoring best on it."""

    attempts: int
    best_model: Solver | None = None
    """The model (never a reference or pasted solution) with the highest mean score."""

    best_mean_score: float | None = None


class TaskSetPage(BaseModel):
    """One page of task sets, most recently updated first."""

    tasksets: list[TaskSetSummary]
    total: int
    """Task sets across every page."""


class PassAtK(BaseModel):
    """The unbiased pass@k estimate (Chen et al., 2021), averaged over environments."""

    k: int
    value: float | None = None
    """Mean over the environments with at least k judged attempts; None if none has."""

    environments: int
    """Environments with at least k judged attempts, the ones ``value`` averages."""


class AttemptTotals(BaseModel):
    """Totals over attempts; an attempt without a verdict is counted, never scored."""

    attempts: int
    judged: int
    """Attempts the verifier judged."""

    passed: int
    """Judged attempts that passed."""

    mean_score: float | None = None
    """Mean score of the judged attempts only."""

    mean_steps: float | None = None
    """Mean steps of the traced attempts; None for console runs, which take no steps."""

    pass_at: list[PassAtK]
    """pass@1, pass@3, pass@5 and pass@10 over the judged attempts."""

    @computed_field  # type: ignore[prop-decorator]
    @property
    def no_verdict(self) -> int:
        """Attempts the verifier or sandbox failed to judge, or that were never scored."""
        return self.attempts - self.judged

    @computed_field  # type: ignore[prop-decorator]
    @property
    def no_verdict_rate(self) -> float | None:
        """Share of the attempts without a verdict; None without attempts."""
        return self.no_verdict / self.attempts if self.attempts else None


class EnvironmentTotals(BaseModel):
    """One environment's totals within a leaderboard row."""

    environment: str
    totals: AttemptTotals


class LeaderboardRow(BaseModel):
    """One solver's results on a task set."""

    solver: Solver
    totals: AttemptTotals
    last_attempt_at: datetime
    """When its latest attempt started."""

    environments_covered: int
    """Environments of the set it attempted."""

    environments: list[EnvironmentTotals]
    """Every environment of the set, in its order, attempted or not."""


class Leaderboard(BaseModel):
    """A task set's or one environment's solvers, best mean score first (those without one last)."""

    rows: list[LeaderboardRow]
    unreadable_traces: int
    """Trace files left out because they could not be read."""


class TaskStats(BaseModel):
    """One environment of a task set across every solver."""

    environment: str
    totals: AttemptTotals
    score_bins: list[int]
    """Judged attempts per score tenth: [0.0, 0.1), [0.1, 0.2), ..., [0.9, 1.0]."""

    reference_score_bins: list[int]
    """Those of them that are runs of the reference solution, per the same tenths. Every
    other attempt is a model's or a pasted solution's, so ``score_bins`` less these is what
    those scored."""

    last_attempt_at: datetime | None = None
    """When the latest attempt started."""

    @computed_field  # type: ignore[prop-decorator]
    @property
    def pass_rate(self) -> float | None:
        """Share of the judged attempts that passed; None before any was judged."""
        return self.totals.passed / self.totals.judged if self.totals.judged else None


class TaskSetTasks(BaseModel):
    """A task set's environments, in its order."""

    environments: list[TaskStats]
    unreadable_traces: int
    """Trace files left out because they could not be read."""


MAX_JOB_EPISODES = 100_000
"""The most episodes one job may have: its environments times its repeats. A job is held
whole. Each episode is queued when the job starts, about 2 kB of memory until it runs, and
is sent with every read of the job, about 300 bytes: 200 MB and 30 MB at this limit. The
limit is per job, so the queued episodes of jobs waiting at once add up."""


class JobCreate(BaseModel):
    """Run one agent and model over environments, each environment *repeats* times.

    An unknown key is refused: a misspelled limit would otherwise be no limit.
    """

    model_config = ConfigDict(extra='forbid')

    name: str = ''
    environments: list[str] = Field(min_length=1)
    agent: AgentKind
    model: str = Field(pattern=r'^\S+$')
    """Provider model id, passed as is."""

    repeats: int = Field(default=1, ge=1)
    """Runs of each environment. :data:`MAX_JOB_EPISODES` bounds it, far below what SQLite
    holds, and says why when it is too many (see :meth:`check_episode_count`)."""

    mode: RunMode = 'local'
    max_seconds: float | None = Field(default=None, gt=0)
    """Wall-clock deadline of each CLI agent episode; required for CLI agents and refused for
    the others, which get no deadline."""

    max_turns: int | None = Field(default=None, ge=1, le=SQLITE_MAX_INT)
    """Most turns the agent takes in each episode, counted as its harness counts them; None
    sets no limit. Refused for an agent whose :data:`AGENT_LIMITS` leave it out."""

    max_cost_usd: Usd | None = Field(default=None, gt=0)
    """Spend at which the agent stops asking the model in each episode, measured with
    *prices*; the reply in flight can pass it. None sets no limit; 0 is refused, as it
    would let the agent ask nothing and still grade the episode. Refused for an agent
    whose :data:`AGENT_LIMITS` leave it out."""

    prices: TokenPrices | None = None
    """The model's token rates. They measure *max_cost_usd*, which needs them, and they
    price each episode's usage in its trace, the one reply of an agent that asks the model
    once included. Claude Code is the exception: once the CLI ends and reports its own
    cost, the trace keeps that one."""

    allow_model_credentials: bool = False
    """CLI agents only: the model's commands can read the API key. They need this or
    *host_relay*."""

    host_relay: bool = False
    """CLI agents only: keep the model credential on the host, which forwards the CLI's model
    calls with its own key or login (see :mod:`deepgym.cli_relay`). They need this or
    *allow_model_credentials*."""

    @model_validator(mode='after')
    def check_limits(self) -> JobCreate:
        """Require only limits the agent takes, and prices with a spend limit."""
        limits = AGENT_LIMITS[self.agent]
        untaken = [
            limit
            for limit in _TURNS_AND_SPEND
            if getattr(self, limit) is not None and limit not in limits
        ]
        if untaken:
            raise ValueError(f'{self.agent} takes no {" or ".join(untaken)} limit')
        if self.max_cost_usd is not None and self.prices is None:
            raise ValueError('max_cost_usd needs prices: they measure the spend')
        return self

    @model_validator(mode='after')
    def check_agent_options(self) -> JobCreate:
        """Require the CLI options exactly for CLI agents, and each environment once."""
        if self.agent in CLI_AGENTS:
            if self.max_seconds is None:
                raise ValueError('CLI agents need max_seconds: the sandbox enforces a deadline')
            if self.allow_model_credentials == self.host_relay:
                raise ValueError(
                    'CLI agents expose the provider API key to the commands the model runs; '
                    'set allow_model_credentials to accept that, or host_relay to keep the key '
                    'on the host: one of them'
                )
        elif self.max_seconds is not None or self.allow_model_credentials or self.host_relay:
            raise ValueError(
                'max_seconds, allow_model_credentials and host_relay are for CLI agents only'
            )
        if len(set(self.environments)) != len(self.environments):
            raise ValueError('environments must be distinct; use repeats to run one again')
        return self

    @model_validator(mode='after')
    def check_episode_count(self) -> JobCreate:
        """Refuse a job of more episodes than :data:`MAX_JOB_EPISODES`."""
        episodes = len(self.environments) * self.repeats
        if episodes > MAX_JOB_EPISODES:
            raise ValueError(
                f'environments times repeats is {episodes} episodes; a job has at most '
                f'{MAX_JOB_EPISODES}, so run it as several jobs, one after another'
            )
        return self


class JobTotals(BaseModel):
    """Counts and means over a job's episodes, or one environment's."""

    episode_count: int
    finished: int
    """Episodes that completed or failed."""

    running: int
    queued: int
    cancelled: int
    judged: int
    """Finished episodes with a verdict."""

    passed: int
    partial: int
    """Judged episodes that did not pass and scored above 0."""

    no_verdict: int
    """Finished episodes without a verdict: the provider or sandbox failed, setup failed, or
    nothing could judge them."""

    no_verdict_reasons: list[ErrorTypeCount]
    """How many of the ``no_verdict`` episodes each ``error_type`` accounts for, most frequent
    first, then by ``error_type``. The counts add up to ``no_verdict``."""

    mean_score: float | None = None
    """Mean score of the judged episodes."""

    usage: Usage | None = None
    """Tokens the episodes' traces reported, added up as a trace adds up its steps; None
    when none reported any, so unknown never reads as 0. A lower bound unless
    ``usage_complete``."""

    cost_usd: float | None = None
    """What that usage cost. None when no episode has a cost, when one that reported usage
    has none, or when not ``usage_complete``: a bill with a part unknown is no total."""

    usage_complete: bool
    """False when a finished episode's usage is not known to be whole: its trace flagged a
    model call that reported none or only part (:attr:`deepgym.traces.Trace.usage_complete`),
    or the episode kept no totals at all (see :attr:`JobEpisode.usage_complete`). An episode
    that asked no model anything used nothing, so it never makes this false."""

    @computed_field  # type: ignore[prop-decorator]
    @property
    def pass_at_1(self) -> float | None:
        """Share of the judged episodes that passed; None before any is judged."""
        return self.passed / self.judged if self.judged else None


class JobSummary(JobTotals):
    """A job as listed in the jobs table."""

    id: str
    name: str
    environments: list[str]
    agent: AgentKind
    model: str
    repeats: int
    mode: RunMode
    provider: str
    """Where the episodes run: 'local', 'daytona' or a sandbox provider."""

    max_seconds: float | None = None
    max_turns: int | None = None
    max_cost_usd: float | None = None
    prices: TokenPrices | None = None
    created_at: str
    cancelled_at: str | None = None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def status(self) -> JobStatus:
        """Queued until an episode starts; cancelling while a cancelled job's started
        episodes finish; then cancelled if any episode was, else completed."""
        if self.running or self.queued:
            if self.cancelled_at:
                return 'cancelling'
            return 'queued' if self.queued == self.episode_count else 'running'
        return 'cancelled' if self.cancelled else 'completed'


class JobPage(BaseModel):
    """One page of the jobs table, newest first."""

    jobs: list[JobSummary]
    total: int
    """Jobs across every page."""


class JobEpisode(BaseModel):
    """One environment x repeat of a job: its state, trace and verdict."""

    environment: str
    repeat: int
    status: EpisodeStatus
    trace_id: str | None = None
    termination: TerminationReason | None = None
    """Why the agent stopped; None until the episode is graded, and when it failed."""

    score: float | None = None
    """None until judged, and when there is no verdict."""

    passed: bool | None = None
    error_type: str | None = None
    error: str | None = None
    duration_ms: float | None = None
    started_at: str | None = None
    finished_at: str | None = None
    steps: int | None = None
    """Steps its trace recorded, rejected actions included, as the trace's own row counts
    them, and 0 for an episode that never got a session; None when the episode kept no
    totals (see ``usage_complete``)."""

    usage: Usage | None = None
    """Tokens its trace reported (:attr:`deepgym.traces.Trace.usage`); None when it reported
    none. A lower bound unless ``usage_complete``."""

    cost_usd: float | None = None
    """What that usage cost (:attr:`deepgym.traces.Trace.cost_usd`): None without a cost for
    every part of it, and when not ``usage_complete``."""

    usage_complete: bool | None = None
    """The trace's own flag: False when a model call reported no usage or only part of it.
    True as well, with no trace, for an episode that ended before its agent could ask a
    model anything: its sandbox never started, or the UI stopped while it was queued. None
    when the episode kept no totals: its trace has not ended, a single-turn attempt failed
    outside its trace, the UI stopped while it ran, the totals could not be stored, or an
    older deepgym stored it. Its trace, if any, still has what was recorded."""

    @computed_field  # type: ignore[prop-decorator]
    @property
    def has_verdict(self) -> bool | None:
        """Whether the episode was judged; None until it finished."""
        if self.status not in ('completed', 'failed'):
            return None
        return self.score is not None


class JobEnvironmentStats(JobTotals):
    """Totals of one environment's episodes in a job."""

    environment: str


class JobDetail(JobSummary):
    """A job with every episode, in environment then repeat order, and per-environment totals."""

    episodes: list[JobEpisode]
    environment_stats: list[JobEnvironmentStats]


class JobRef(BaseModel):
    """A job as a row of another list names it."""

    model_config = ConfigDict(frozen=True)

    id: str
    name: str
    """The name the job was given; empty when it was given none."""


class ProviderStatus(BaseModel):
    """Whether a model provider's API key is set; the key itself is never sent."""

    provider: ModelProvider
    env_var: str
    key_set: bool


class AgentOption(BaseModel):
    """An agent kind a job can run, the environments it fits, and whether it can run here."""

    kind: AgentKind
    label: str
    provider: ModelProvider
    env_kind: EnvKind
    cli: bool
    """Needs max_seconds, and allow_model_credentials or host_relay (see :class:`JobCreate`)."""

    limits: tuple[JobLimit, ...]
    """The limits a job can set for it (:data:`AGENT_LIMITS`); one that sets another is
    refused."""

    unavailable: str | None = None
    """Why it can't run here (a missing key or SDK); None when it can."""


class JobProviders(BaseModel):
    """Usable providers and the agent kinds jobs can run."""

    providers: list[ProviderStatus]
    agents: list[AgentOption]


class Grade(BaseModel):
    """A grade as the console shows it: a score and pass only with a verdict."""

    has_verdict: bool
    """Whether the verifier judged the episode; False while it is unscored."""

    score: float | None = None
    passed: bool | None = None
    error_type: str | None = None
    """The result's error type; always set when a result has no verdict."""


class TraceRow(Grade):
    """A trace as listed in the traces table."""

    id: str
    """The trace id."""

    environment: str | None = None
    agent: str
    model: str | None = None
    provider: str
    status: TraceStatus
    """'complete' once the episode has a final result, judged or not, else 'incomplete'."""

    verdict: TraceVerdict
    """'no_verdict' while unscored, or when the verifier or sandbox failed to judge it."""

    error: str | None = None
    """What ended the episode early, if anything did."""

    steps: int
    """Every action taken, rejected ones included, or for a CLI run its turns
    (``TraceSummary.cli_turns``)."""
    duration_ms: float | None = None
    """From the start of the episode to its end; None until it ends."""

    started_at: AwareDatetime
    finished_at: AwareDatetime | None = None


class TraceFilters(BaseModel):
    """Which traces to list: each filter keeps the traces with any of its values."""

    model_config = ConfigDict(frozen=True)

    environment: list[str] | None = None
    agent: list[str] | None = None
    model: list[str] | None = None
    verdict: list[TraceVerdict] | None = None
    status: list[TraceStatus] | None = None
    has_verdict: bool | None = None

    def matches(self, row: TraceRow) -> bool:
        """Whether *row* passes every filter that is set."""
        return (self.has_verdict is None or row.has_verdict == self.has_verdict) and all(
            wanted is None or value in wanted
            for wanted, value in (
                (self.environment, row.environment),
                (self.agent, row.agent),
                (self.model, row.model),
                (self.verdict, row.verdict),
                (self.status, row.status),
            )
        )


class TraceFacets(BaseModel):
    """Every value the environment, agent and model filters of a list can take, and how many
    of its rows have each verdict, across all the rows whatever the filters."""

    environments: list[str]
    agents: list[str]
    models: list[str]
    verdicts: dict[TraceVerdict, int]
    """Rows per verdict; a verdict no row has is 0."""


class TraceFilePage(BaseModel):
    """One page of the trace files table, newest first."""

    traces: list[TraceRow]
    total: int
    """Matching traces across every page."""

    facets: TraceFacets
    unreadable: int
    """Trace files in the directory that could not be read, so are not listed."""


class TraceFileDetail(TraceRow):
    """A trace file in full, each screenshot replaced by the URL that serves it."""

    trace: Trace
    prior_grades: list[Grade]
    """The trace's ``prior_results`` as graded, oldest first."""


class TraceQA(BaseModel):
    """The per-trace QA checks run on one trace, and what they found."""

    trace_id: str
    checks: list[TraceCheck]
    """Every check that ran, whether it found anything or not."""

    findings: list[TraceFinding]
    """Most severe first, then by step."""


def _in_utc(moment: datetime) -> datetime:
    """Return *moment* in UTC.

    Raises:
        ValueError: If it falls outside the years a datetime holds once in UTC.
    """
    try:
        return moment.astimezone(timezone.utc)
    except OverflowError as exc:
        raise ValueError('is out of range once converted to UTC') from exc


UtcTime = Annotated[AwareDatetime, AfterValidator(_in_utc)]


class LabelQuery(BaseModel):
    """Which labels to list: those matching every filter given."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    type: LabelType | None = None
    target_kind: TargetKind | None = None
    target_id: str | None = None
    step: int | None = Field(default=None, ge=0, le=SQLITE_MAX_INT)
    name: str | None = None
    source: LabelSource | None = None
    author: str | None = None
    blind: bool | None = None
    rubric_version: str | None = None
    rubric_sha256: str | None = None
    group_id: str | None = None
    since: UtcTime | None = None
    """Created at or after this time."""

    until: UtcTime | None = None
    """Created before this time."""

    after_seq: int | None = Field(default=None, ge=0, le=SQLITE_MAX_INT)
    """Only labels stored after the one at this ``seq``: what a sync hasn't seen yet."""

    current: bool = False
    """Only records still in force: nothing supersedes them, and they aren't retractions
    (``deepgym.labels.current_labels``). Safe to combine with any other filter."""


class LabelPage(BaseModel):
    """One page of labels, oldest first."""

    labels: list[Label]
    total: int
    """Matching labels across every page."""


class ReviewerBody(BaseModel):
    """Who asks for an item, or hands one back."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    reviewer: Name


class ReviewSubmit(ReviewerBody):
    """A reviewer's review of an item they hold."""

    labels: list[ReviewLabel] = Field(min_length=1)


TraceSource = Literal['console', 'file']
"""Where the console read a trace: its database (``record_episode(tr.trace)``) or a trace
file ``dg.trace`` wrote in the traces directory."""


class TraceListRow(TraceRow):
    """A trace as ``/api/traces`` lists it: the traces-table row, the summary columns of a
    Parquet export (:func:`deepgym.traces.summary_row`, without the trace itself) and where
    its copies are."""

    trace_id: str
    """The same as ``id``."""

    env_name: str | None = None
    """The same as ``environment``."""

    title: str
    """The run's title, for people: the registered environment's ``name`` where
    ``environment`` is one of its ``recorded_names``; else the environment name given to the
    last console episode recorded from the trace (``record_episode(environment=...)``); else
    ``environment``, or empty without one. Filter and key on ``environment``, not on this."""

    env_variant: int | None = None
    usage: Usage | None = None
    """Token totals; None when none were reported, and in a row read from a trace file
    alone, whose list entry never parses the steps (``usage_complete`` is then None too)."""

    cost_usd: float | None = None
    usage_complete: bool | None = None
    sources: list[TraceSource]
    """Every place a copy of it was read from. The row describes those copies merged as the
    trace's detail merges them: the copy that got furthest."""

    job: JobRef | None
    """The job whose episode was written to this trace; None when no job's was."""


class TraceConflict(BaseModel):
    """A trace id whose stored copies don't read as one trace, so it is left out."""

    model_config = ConfigDict(frozen=True)

    trace_id: str
    reason: Literal['copies_disagree', 'case_collision']
    """``copies_disagree``: keeping either copy would drop the other
    (:func:`deepgym.traces.merge_copies`). ``case_collision``: another trace's id is the same
    but for case, which exports can't tell apart."""
    episodes: tuple[str, ...]
    """The console episodes holding its copies; none if only a trace file holds it."""
    sources: tuple[TraceSource, ...]
    """Every place a copy of it is."""
    detail: str
    """Why, as a sentence to show as it is. It names the trace ids in plain words."""


class StoredProblems(BaseModel):
    """Stored traces a route left out: whatever was asked, these never read as one trace."""

    conflicts: list[TraceConflict] = Field(default_factory=list)
    unreadable: list[str] = Field(default_factory=list)
    """Episodes whose stored trace doesn't read as a trace."""

    unreadable_files: int = 0
    """Trace files in the traces directory left out because they could not be read: one
    with no summary, and one read in full that doesn't read or holds another trace by then.
    The trace list reads the one file of a trace from its summary alone; a scan and a
    dataset build read it in full too."""


class TracePage(StoredProblems):
    """One page of every trace the console reads, newest first unless sorted, and every
    stored trace left out."""

    traces: list[TraceListRow]
    total: int
    """Matching traces across every page."""

    facets: TraceFacets
    """The filter values and the count per verdict, across all traces whatever the filters."""


class AttemptRow(Grade):
    """One attempt at an environment as listed among every solver's: a trace (an episode
    by an agent and model) or a console run of a reference or pasted solution."""

    id: str
    """Unique among the attempts. Neither a trace id nor a run id: open the attempt by
    ``trace_id`` or ``run_id``."""

    solver: Solver
    environment: str | None = None
    """The name the attempt was recorded under."""

    title: str
    """The attempt's title, for people. A trace's is its ``/api/traces`` row's; a solution
    run's is the registered environment's ``name`` where ``environment`` is one of its
    ``recorded_names``, else ``environment``. Filter and key on ``environment``."""

    status: AttemptStatus
    provider: str
    """Where it ran: the provider a trace's provenance names, or a solution run's sandbox
    provider (``local``, ``daytona`` and so on)."""

    verdict: TraceVerdict
    """'no_verdict' until something judges the attempt, and when the verifier or sandbox
    failed to; ``status`` tells the two apart."""

    steps: int | None = None
    """Actions taken; None for a solution run."""

    duration_ms: float | None = None
    started_at: AwareDatetime
    """When the episode started, or the solution run was queued."""

    trace_id: str | None = None
    """The trace that holds the attempt (``/api/traces/{trace_id}``); None for a solution run."""

    run_id: str | None = None
    """The solution run (``/api/runs/{run_id}``); None for a trace."""

    group_id: str | None = None
    """The group a solution run was started in; None for a trace."""

    job: JobRef | None = None
    """The job whose episode wrote the trace, as on its ``/api/traces`` row; None for a
    solution run, and for a trace no job episode wrote."""

    @property
    def agent(self) -> str | None:
        """The solver's agent, where a trace row has it; None for a solution run."""
        return self.solver.agent

    @property
    def model(self) -> str | None:
        """The solver's model, where a trace row has it; None for a solution run."""
        return self.solver.model


class AttemptFilters(BaseModel):
    """Which attempts to list, whatever their solver kind: each filter keeps the attempts
    with any of its values."""

    model_config = ConfigDict(frozen=True)

    environment: list[str] | None = None
    agent: list[str] | None = None
    model: list[str] | None = None
    verdict: list[TraceVerdict] | None = None
    status: list[AttemptStatus] | None = None
    provider: list[str] | None = None
    job_id: list[str] | None = None
    """The jobs whose episodes wrote the trace; a solution run has none, so it is left out."""
    group_id: str | None = None

    def matches(self, row: AttemptRow) -> bool:
        """Whether *row* passes every filter that is set."""
        return (self.group_id is None or row.group_id == self.group_id) and all(
            wanted is None or value in wanted
            for wanted, value in (
                (self.environment, row.environment),
                (self.agent, row.agent),
                (self.model, row.model),
                (self.verdict, row.verdict),
                (self.status, row.status),
                (self.provider, row.provider),
                (self.job_id, row.job.id if row.job else None),
            )
        )


class AttemptPage(StoredProblems):
    """One page of every attempt the console reads, newest first unless sorted, and every
    stored trace left out."""

    attempts: list[AttemptRow]
    total: int
    """Matching attempts across every page."""

    counts: dict[SolverKind, int]
    """Attempts per solver kind that pass every filter but the one on kind, so each count
    is the total that kind alone would list; a kind with none is 0."""

    facets: TraceFacets
    """The filter values and the count per verdict, across all attempts whatever the
    filters."""


class TraceDetail(TraceListRow):
    """A whole trace, its usage and cost totals included, with its current labels."""

    trace: Trace
    """With each screenshot inline as base64, or as the URL that serves it when asked
    (``?screenshots=url``)."""

    prior_grades: list[Grade]
    """The trace's ``prior_results`` as graded, oldest first."""

    labels: list[Label]
    """The trace's records still in force, its steps' included (``/api/labels/current``)."""
    episode_labels: list[Label]
    """The records in force on the console episodes recorded from it, in ``seq`` order. An
    episode numbers its replay frames, not the trace's steps: frame k shows step k's
    observation (the initial one for k = 0) and step k + 1's action, when no action was
    rejected."""
    unreadable: list[str]
    """Episodes holding a copy of it (or of an id differing only in case) that doesn't
    read as a trace; the copies that do read are merged without them."""
    termination: TerminationReason | None
    """Why the agent stopped, as on the job episode written to this trace
    (``JobEpisode.termination``); None for a trace no job episode was written to, while
    that episode runs, and when it failed."""

    @computed_field  # type: ignore[prop-decorator]
    @property
    def cli_turns(self) -> list[CliTurn] | None:
        """The turns of a trace whose every step is a CLI run, in order, the steps the
        console lists for it (``trace_turns`` in :mod:`deepgym.traces.cli_turns`); None for
        any other trace."""
        return trace_turns([step.action for step in self.trace.steps])


class ScanCreate(BaseModel):
    """Rule scanners to run over the console's traces."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    scanners: list[RuleScanner] = Field(min_length=1)
    """What ``deepgym traces scan --config`` reads: ``pattern`` and ``protected_paths``."""

    trace_ids: list[Name] | None = Field(default=None, min_length=1)
    """The traces to scan, each read once; None scans every one."""

    write_labels: bool = False
    """Store a label per finding and per scan error, all in one transaction."""

    run_id: Name | None = None
    """The report's ``run_id``, so the labels' ids and ``group_id``; a retry with the same
    one stores nothing new. Generated when None."""


class ScanResult(ScanReport, StoredProblems):
    """A scan report, and the stored traces left out of it because they don't read as one."""


def _dataset_folder(folder: str) -> str:
    """Refuse a dataset folder name that isn't one visible folder in the datasets directory.

    Raises:
        ValueError: If it holds ``/``, ``\\`` or ``:``, starts with a dot, or is longer than
            :data:`~deepgym.dataset.manifest.MAX_FOLDER_BYTES` in UTF-8.
    """
    if any(char in folder for char in '/\\:') or folder.startswith('.'):
        raise ValueError(
            f'{folder!r} is not a folder name in the datasets directory: it may not hold '
            '"/", "\\" or ":", or start with "."'
        )
    if (size := len(folder.encode())) > MAX_FOLDER_BYTES:
        raise ValueError(
            f'the folder name is {size} bytes in UTF-8; at most {MAX_FOLDER_BYTES} fit'
        )
    return folder


DatasetFolder = Annotated[Name, AfterValidator(_dataset_folder)]
"""A dataset's folder in the console's datasets directory: ``<name>-<version>``."""


class DatasetBuild(BaseModel):
    """A dataset to build from the console's traces and labels."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    spec: DatasetSpec
    name: Name
    version: Name
    formats: tuple[ExportFormat, ...] = Field(default=('jsonl',), min_length=1)

    @property
    def folder(self) -> str:
        """The folder it is written to in the datasets directory."""
        return f'{self.name}-{self.version}'

    @model_validator(mode='after')
    def check_folder(self) -> DatasetBuild:
        """Refuse a name and version that would leave the datasets directory."""
        _dataset_folder(self.folder)
        return self


class DatasetBuilt(StoredProblems):
    """A dataset written into the datasets directory."""

    dataset: str
    """Its folder, ``<name>-<version>``."""

    sha256: str
    """SHA-256 of its ``manifest.json``: the identifier to publish."""

    counts: DatasetCounts


class DatasetListing(BaseModel):
    """A folder of the datasets directory, with its manifest as read (not verified)."""

    dataset: str
    sha256: str | None
    """SHA-256 of its ``manifest.json``; None without one."""

    manifest: DatasetManifest | None
    error: str | None = None
    """Why there is no manifest: none, or one that doesn't read as a manifest."""


class DatasetPage(BaseModel):
    """One page of the datasets directory, by folder name."""

    datasets: list[DatasetListing]
    total: int
    """Folders across every page."""


class DatasetVerify(BaseModel):
    """A dataset of the datasets directory to check against its manifest."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    dataset: DatasetFolder
    sha256: str | None = Field(default=None, pattern=r'^[0-9a-fA-F]{64}$')
    """The SHA-256 it was published with; without one, only self-consistency is checked."""


class DatasetVerification(BaseModel):
    """What :func:`deepgym.dataset.verify_dataset` found."""

    dataset: str
    valid: bool
    sha256: str | None
    """SHA-256 of its ``manifest.json`` as it is now; None without one."""

    manifest: DatasetManifest | None
    """The manifest, when the folder matches it."""

    problems: list[str]
    """Every problem found; empty when valid."""
