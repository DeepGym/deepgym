"""Pydantic data models for DeepGym."""

from __future__ import annotations

import base64
import hashlib
import logging
import math
import os
import uuid
from datetime import datetime, timezone
from enum import Enum
from functools import cached_property
from pathlib import Path, PurePath, PurePosixPath, PureWindowsPath
from typing import Annotated, Any, ClassVar, Literal, get_args

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    JsonValue,
    PrivateAttr,
    SerializationInfo,
    computed_field,
    field_serializer,
    field_validator,
    model_validator,
)

from deepgym.exceptions import InvalidScoreError
from deepgym.file_content import FileContent
from deepgym.hidden_kept import HiddenKept
from deepgym.json_reading import CUT, whole_json, whole_text
from deepgym.local_reads import kept_by_repositories
from deepgym.text_reading import read_text
from deepgym.tools import HttpTool
from deepgym.unknown_fields import WarnsOfUnknownFields

logger = logging.getLogger(__name__)

# Float noise this far outside [0, 1] is clamped; anything further is a verifier bug.
SCORE_TOLERANCE = 1e-6

MODEL_FAULT_ERRORS = frozenset(
    {
        'invalid_patch',
        'patch_apply_failed',
        'test_infra_tampering',
        'policy_sandbox_failure',
        'solution_timeout',
        'solution_error',
        'desktop_action_failure',
        'capture_provider_failure',
    }
)
"""error_type values that are the model's own fault (a patch that is malformed, doesn't
apply, or touches test infrastructure; code it wrote that killed the grading harness once
its tests ran, or a sandbox it broke, hung or exhausted, see
:func:`~deepgym.exceptions.is_infrastructure_failure`; a solution that ran past its time
limit, or failed or broke the verifier any other way once its output was in play; a
provider failure it may have caused, see ``CHARGED_PROVIDER_ERRORS``): a real 0 to learn
from, not a missing verdict. A timeout on DeepGym's side is ``timeout``, which has no
verdict."""

CHARGED_PROVIDER_ERRORS = frozenset({'desktop_action_failure', 'capture_provider_failure'})
"""Model faults that are provider failures the agent may have caused: on a Windows desktop,
once it acted, under a click, key or screenshot (``desktop_action_failure``) or the capture
of its work directory and its restore in the grader (``capture_provider_failure``), see
:class:`~deepgym.exceptions.PolicyProviderError`; on an E2B desktop, under a click, key or
screenshot. A judged 0 in training, since the agent can break the provider's daemon on
Windows and the display it runs on E2B, but a provider outage looks the same, so a
difficulty screen counts them as unknown, never as a miss."""

AMBIGUOUS_FAULT_ERRORS = frozenset({'policy_sandbox_failure', *CHARGED_PROVIDER_ERRORS})
"""Model faults a provider can cause too: the sandbox died or hung after the agent acted
(an operator or the provider killing it reads the same), and ``CHARGED_PROVIDER_ERRORS``.
Their 0 stands for training. The DeepGym UI leaves such a run out, and QA, where no policy
acts, takes it for no evidence (:func:`~deepgym.qa.evidence.as_evidence`)."""


FINGERPRINT = 'deepgym_fingerprint'
"""Serialization context key :func:`deepgym.traces.schema.environment_sha256` sets. A field
naming a file or folder then serializes as a hash of what is there, so an environment's
fingerprint changes when that content does, not when it moves."""


def fingerprinting(info: SerializationInfo) -> bool:
    """Whether a serializer runs for an environment fingerprint (see :data:`FINGERPRINT`)."""
    return isinstance(info.context, dict) and info.context.get(FINGERPRINT) is True


def stated_difficulty(env: Environment | MultiTurnEnvironment) -> dict[str, Difficulty]:
    """The ``difficulty`` that somebody gave *env*, as a field to pass on; empty if nobody did."""
    return {'difficulty': env.difficulty} if 'difficulty' in env.model_fields_set else {}


def is_verdict(exit_code: int | None, error_type: str | None) -> bool:
    """False when a verifier or sandbox failed instead of judging the solution.

    That is any *error_type* other than a model fault (see ``MODEL_FAULT_ERRORS``), or
    the verifier-error exit code 2.
    """
    return exit_code != 2 and (error_type is None or error_type in MODEL_FAULT_ERRORS)


def checked_score(value: object) -> float:
    """Return *value* as a reward in [0, 1], clamping only float noise.

    NaN, infinities, and scores clearly outside [0, 1] are verifier bugs; letting
    them through (or clamping them) would hand the policy free reward. So is a whole
    number too large for a float, which JSON can carry.

    Raises:
        InvalidScoreError: If *value* isn't a finite number within [0, 1].
    """
    try:
        score = float(value)  # type: ignore[arg-type]
    except OverflowError as exc:
        raise InvalidScoreError('Verifier returned a score too large for a float') from exc
    except (TypeError, ValueError) as exc:
        raise InvalidScoreError(f'Verifier returned a non-numeric score: {value!r}') from exc
    if not -SCORE_TOLERANCE <= score <= 1 + SCORE_TOLERANCE:  # also False for NaN
        logger.warning('Verifier returned invalid score %r; no verdict', score)
        raise InvalidScoreError(f'Verifier returned invalid score {score!r}; must be in [0, 1]')
    return min(1.0, max(0.0, score))


def finite_components(components: dict[str, float] | None) -> dict[str, float] | None:
    """Return *components* if every one is finite.

    A NaN or infinite component is a verifier bug, like an invalid score: zeroing it
    would hand a trainer a fabricated 0 under an otherwise valid verdict.

    Raises:
        InvalidScoreError: If a component is NaN or infinite.
    """
    bad = [key for key, value in (components or {}).items() if not math.isfinite(value)]
    if bad:
        raise InvalidScoreError(f'Verifier returned non-finite reward components {bad}')
    return components


VerifierMode = Literal['auto', 'script', 'verify_function', 'body']
Difficulty = Literal['easy', 'medium', 'hard', 'unmeasured']
DIFFICULTIES: tuple[Difficulty, ...] = get_args(Difficulty)

# Files the judge directory always contains; support files can't shadow them.
RESERVED_JUDGE_FILES = frozenset({'verifier.py', 'deepgym_solution.py', 'test_cases.json'})

REFERENCE_FILES = ('reference_solution.py', 'reference_solution.diff', 'reference_solution.jq')
"""Where an env folder keeps the model output that must score 1.0."""

REFERENCE_ACTIONS = 'reference_actions.json'
"""Where a multi-turn env folder keeps the scripted episode that must score 1.0: a JSON list
of actions, or for a computer-use env one such list per variant, in variants.json order."""

CONTROLS_DIR = 'controls'
"""Where an env folder keeps answers that must pass, fail or earn zero in QA."""


def is_control(rel: str) -> bool:
    """Whether env-folder path *rel* is under :data:`CONTROLS_DIR`, in any case: on a
    case-insensitive filesystem ``Controls/`` is the same folder QA reads."""
    return rel.split('/', 1)[0].casefold() == CONTROLS_DIR


def stays_inside(path: str, kind: type[PurePath] = PurePosixPath) -> bool:
    """Whether *path*, read as a *kind* path, names something inside the folder it is
    relative to: it is not absolute, has no drive or ``..`` part, is not empty, and has no
    null byte, which no file's name can have."""
    rel = kind(path)
    return bool(rel.parts) and not rel.anchor and '..' not in rel.parts and '\0' not in path


_INSIDE = 'a relative path without ".." or a null byte'
"""What :func:`stays_inside` asks of a path, in words."""


class Environment(WarnsOfUnknownFields):
    """Define a task environment for RL evaluation.

    The environment specifies the task prompt, verifier logic, execution
    constraints, and optional pre-built sandbox snapshot.
    """

    takes_patch: ClassVar[bool] = False
    """Whether an answer is a patch that the environment applies to a repository by itself."""

    name: str | None = None
    """Optional stable environment identifier used for routing and reporting."""

    task: str
    """The task description / prompt presented to the model."""

    type: Literal['coding', 'computer-use', 'tool-use'] = 'coding'
    """Environment type: coding, computer-use, or tool-use."""

    verifier_code: str = ''
    """Python source code of the verifier script."""

    verifier_path: Path | None = None
    """Optional filesystem path to a verifier script (alternative to inline code)."""

    @field_serializer('verifier_path', when_used='json')
    def _verifier_path_json(self, path: Path | None, info: SerializationInfo) -> str | None:
        """The path; in a fingerprint (:data:`FINGERPRINT`), the hash of the verifier's source."""
        if path is None or not fingerprinting(info):
            return None if path is None else str(path)
        return hashlib.sha256(self.verifier_source.encode('utf-8')).hexdigest()

    @model_validator(mode='after')
    def check_verifier_source(self) -> Environment:
        """Ensure a verifier is given and support file names are safe."""
        if not self.verifier_code and self.verifier_path is None:
            raise ValueError('Either verifier_code or verifier_path must be provided')
        for name in self.support_files:
            if not stays_inside(name):
                raise ValueError(f'support file {name!r} must be {_INSIDE}')
            if name in RESERVED_JUDGE_FILES:
                raise ValueError(f'support file {name!r} would replace a judge file')
        return self

    @property
    def verifier_source(self) -> str:
        """The verifier's source code, from verifier_path or verifier_code."""
        if self.verifier_path is not None:
            return read_text(self.verifier_path)
        return self.verifier_code

    _kept_folders: tuple[str, ...] = PrivateAttr(default=())

    @property
    def own_folders(self) -> tuple[str, ...]:
        """The real paths of the folders with the environment's own files: that of the verifier,
        those where the verifier and the reference really lie if they are links, and where the
        repository around them keeps the same files."""
        if self.verifier_path is None:
            return self._kept_folders
        files = [file for file in (self.verifier_path, self.reference_solution_path) if file]
        folders = [self.verifier_path.parent, *(Path(os.path.realpath(f)).parent for f in files)]
        real = dict.fromkeys(map(os.path.realpath, folders))
        kept = (path for folder in real for path in kept_by_repositories(folder))
        return tuple(real | dict.fromkeys(kept))

    def with_verifier(self, code: str, **changes: object) -> Environment:
        """This environment with the verifier *code* in place of its own, and with *changes*. Its
        own files stay hidden from the answers."""
        verifier = {'verifier_path': None, 'verifier_code': code}
        copy = self.model_copy(update={**verifier, **changes})
        copy._kept_folders = self.own_folders
        return copy

    @property
    def reference_solution_path(self) -> Path | None:
        """The first native reference file next to the verifier, in load order."""
        if self.verifier_path is None:
            return None
        folder = self.verifier_path.parent
        return next((folder / name for name in REFERENCE_FILES if (folder / name).is_file()), None)

    @property
    def reference_solution(self) -> str | None:
        """The first reference answer beside the verifier, expected to score 1.0."""
        path = self.reference_solution_path
        return read_text(path) if path else None

    @cached_property
    def _patch_sources(self) -> dict[str, str]:
        """Folder-loader aliases for native reference patches; the judge stages support_files."""
        return {}

    @property
    def patch_files(self) -> dict[str, str]:
        """Pristine files under the names a native diff and its executed code use."""
        if not self._patch_sources:
            return self.support_files
        files = dict(self.support_files)
        for path, staged in self._patch_sources.items():
            if staged not in self.support_files:
                raise ValueError(f'Missing staged patch source {staged!r}')
            if path in files and files[path] != self.support_files[staged]:
                raise ValueError(f'Ambiguous patch source {path!r}')
            files[path] = self.support_files[staged]
        return files

    language: str = 'python'
    """Programming language for the solution."""

    timeout: int = Field(default=30, ge=1)
    """Total time budget for the verifier run, in seconds. Like :attr:`case_timeout`, it does not
    count what the solution waited for a CPU: by the clock a run may last three times as long, or
    ten seconds more if that is longer."""

    case_timeout: int = Field(default=10, ge=1)
    """Seconds one call into the solution may take; a slow case fails on its own."""

    verifier_mode: VerifierMode = 'auto'
    """How to run the verifier: 'script' (has a main block), 'verify_function'
    (defines verify()), 'body' (function body), or 'auto' to detect by parsing."""

    support_files: dict[str, str] = Field(default_factory=dict)
    """Extra files placed next to the verifier and importable by it (name -> content)."""

    difficulty: Difficulty = 'unmeasured'
    """How hard the task is, in the words of its maker."""

    domain: str = 'coding'
    """Task domain (e.g. coding, math, reasoning)."""

    tags: list[str] = Field(default_factory=list)
    """Freeform tags for filtering and categorization."""

    test_cases: list[dict] | None = None
    """Optional list of test-case dicts passed to the verifier."""

    snapshot: str | None = None
    """Pre-built Daytona snapshot name with dependencies pre-installed."""

    image: str | None = None
    """Image to boot the sandbox from, e.g. 'python:3.11-slim': a registry image for docker,
    apple, modal and daytona (a snapshot wins), a template id for e2b. None uses the
    provider's default. It must run as root and have python3, bash, useradd and util-linux
    (setpriv, unshare, nsenter, mount), as Debian and Ubuntu images do."""

    env_vars: dict[str, str] | None = None
    """Environment variables to inject into the sandbox."""


class EnvMetadata(BaseModel):
    """Schema of an environment folder's metadata.json, as ``deepgym check`` validates it.

    Unknown keys are rejected so a typo ('dificulty') fails instead of silently
    falling back to a default.
    """

    model_config = ConfigDict(frozen=True, extra='forbid')

    id: str | None = None
    name: str = Field(min_length=1)
    type: Literal['coding', 'computer-use', 'tool-use', 'multi-turn'] = 'coding'
    difficulty: Difficulty = 'unmeasured'
    domain: str = 'coding'
    family: str | None = None
    language: str = 'python'
    tags: list[str] = Field(default_factory=list)
    support_files: list[str] = Field(default_factory=list)
    """Files the verifier imports, relative to the folder (single-turn: placed next to it;
    multi-turn: prepended to it, since it runs where the agent can rewrite files). A file
    is placed by its name; a folder stands for every file under it, each placed at its
    path below that folder."""
    prompt_files: list[str] = Field(default_factory=list)
    """Single-turn support files under repo/ whose contents are appended to the task."""
    verifier_mode: VerifierMode = 'auto'
    timeout: int = Field(default=30, ge=1)
    case_timeout: int = Field(default=10, ge=1)
    image: str | None = None
    snapshot: str | None = None
    """Multi-turn and computer-use envs: the Daytona snapshot their sessions boot."""
    max_steps: int | None = Field(default=None, ge=1)  # None: no step limit
    timeout_per_step: int = Field(default=30, ge=1)
    allowed_actions: list[str] | None = None
    """This key and the next two are a multi-turn env's (see :class:`MultiTurnEnvironment`), which
    checks what they hold as it loads."""
    tools: list[dict[str, JsonValue]] = Field(default_factory=list)
    root_tool_settle: str = ''
    repo_dir: str | None = None
    """Image-based repo patch envs (test_patch.diff): where the repo lives in the image."""
    test_command: str | None = None
    """Image-based repo patch envs: the command whose exit code scores the patch."""


def _in_words(value: object) -> str:
    """*value*, which can be any JSON, as text."""
    try:
        return str(value)
    except RecursionError:
        return CUT


Words = Annotated[str, BeforeValidator(_in_words)]
"""Text of a verdict that is only there to be read. A value of another kind is kept as its text, as
it says nothing against the score."""


class CaseResult(BaseModel):
    """Result of a single test case within a verifier.

    Enable fine-grained reward shaping for GRPO training by reporting
    which specific tests passed or failed, along with diagnostic summaries.
    """

    id: Words = ''
    """Identifier for this test case (e.g. 'test_0', 'edge_case_empty')."""

    passed: bool
    """Whether this specific test case passed."""

    score: float = Field(default=1.0, ge=0.0, le=1.0)
    """Score for this test case (0.0-1.0). Defaults to 1.0 if passed, 0.0 if failed."""

    input_summary: Words = ''
    """Brief summary of the test input (truncated for large inputs)."""

    expected_summary: Words = ''
    """Brief summary of the expected output."""

    actual_summary: Words = ''
    """Brief summary of the actual output produced."""

    error: Words | None = None
    """Error message if the test case raised an exception."""

    execution_time_ms: float = 0.0
    """Execution time for this specific test case in milliseconds."""

    @field_validator('error', mode='before')
    @classmethod
    def no_error(cls, value: object) -> object:
        """Take False, 0 or an empty list for no error, as a case that gives one names no reason."""
        return value if isinstance(value, str) else value or None

    @field_validator('execution_time_ms')
    @classmethod
    def zero_non_finite_time(cls, value: float) -> float:
        """Zero a NaN or infinite timing, which JSON can't carry and would fail to reload."""
        return value if math.isfinite(value) else 0.0

    @model_validator(mode='before')
    @classmethod
    def check_score(cls, data: object) -> object:
        """Clamp float noise; reject a NaN, infinite or out-of-range score.

        Raises:
            InvalidScoreError: Never a 0: that would be a trainable reward the verifier
                didn't give, under an otherwise valid verdict.
        """
        if isinstance(data, dict) and 'score' in data:
            return {**data, 'score': checked_score(data['score'])}
        return data

    @model_validator(mode='after')
    def no_credit_for_unscored_failure(self) -> CaseResult:
        """Score a failed case 0 unless the verifier gave it an explicit partial score."""
        if not self.passed and 'score' not in self.model_fields_set:
            self.score = 0.0
        return self


class _GradingRun:
    """What the host knows of a run follows in-memory copies, outside the grade's schema and
    equality."""

    _execution_nonce: str | None = None
    _no_provider: bool = False
    """Whether a :class:`~deepgym.exceptions.ProviderUnavailableError` ended the run."""
    _sandbox_died: bool = False
    """Whether a :class:`~deepgym.exceptions.SandboxDiedError` did."""
    _passed_as: object = None
    """What the verifier printed for ``passed`` if it is neither true nor false, such as 1."""


class VerifierResult(_GradingRun, BaseModel):
    """Represent structured output from a verifier script.

    Verifiers must print a JSON object to stdout conforming to this schema.
    """

    schema_version: Words = '1.0'
    """Protocol version for forward compatibility."""

    score: float = Field(ge=0.0, le=1.0)
    """Numeric score between 0 and 1."""

    passed: bool
    """Whether the solution passed the verifier's acceptance criteria."""

    details: Words | None = None
    """Optional human-readable explanation."""

    reward_components: dict[str, float] | None = None
    """Breakdown of shaped rewards (e.g. correctness, style, efficiency)."""

    @field_validator('reward_components')
    @classmethod
    def check_components(cls, value: dict[str, float] | None) -> dict[str, float] | None:
        """Reject NaN/inf components before they reach a trainer."""
        return finite_components(value)

    metrics: dict[str, Any] | None = None
    """Execution metrics (e.g. execution_time, memory_used)."""

    seed: int | None = None
    """Random seed used, for reproducibility."""

    truncated: bool = False
    """Whether execution was cut short (e.g. timeout)."""

    error_type: str | None = None
    """Category of error if one occurred (timeout, runtime_error, import_error, etc.)."""

    cases: list[CaseResult] | None = None
    """Per-test-case breakdown. Enable fine-grained reward shaping for GRPO training."""


class RunResult(_GradingRun, BaseModel):
    """Represent the result of a single environment run."""

    score: float = Field(ge=0, le=1)
    """Normalized score from the verifier."""

    passed: bool
    """Whether the solution passed."""

    output: str
    """Verifier details/summary string."""

    stderr: str
    """Captured stderr from verifier execution."""

    exit_code: int
    """Process exit code."""

    execution_time_ms: float
    """Wall-clock execution time in milliseconds."""

    sandbox_id: str
    """Identifier of the sandbox used for this run."""

    reward_components: dict[str, float] | None = None
    """Shaped reward breakdown passed through from the verifier."""

    @field_validator('reward_components')
    @classmethod
    def check_components(cls, value: dict[str, float] | None) -> dict[str, float] | None:
        """Reject NaN/inf components before they reach a trainer."""
        return finite_components(value)

    metrics: dict[str, Any] | None = None
    """Execution metrics passed through from the verifier."""

    seed: int | None = None
    """Random seed used by the verifier, for reproducibility."""

    truncated: bool = False
    """Whether execution was cut short."""

    error_type: str | None = None
    """Category of error if one occurred."""

    cases: list[CaseResult] | None = None
    """Per-test-case breakdown passed through from the verifier. For a Harbor task it is what the
    tests reported, to read only (see :func:`of_harbor`)."""

    isolation: Literal['macos', 'bwrap', 'none'] | None = None
    """How a local run isolated the solution: ``sandbox-exec``, ``bwrap``, or ``none`` when
    ``DEEPGYM_ALLOW_UNSANDBOXED`` let it run unsandboxed. A local session's agent actions
    always run unsandboxed (``none``). None for a run in a sandbox provider, where the
    solution and the agent always run as a separate user, except on a Windows desktop
    (``os='windows'``), whose agent is the sandbox's administrator (see
    :class:`~deepgym.windows_session.WindowsBackend`)."""

    sandbox_lifetime_s: int | None = None
    """How many seconds after its creation the provider retires a session's sandbox, as the
    provider granted it: E2B grants what the account's plan allows, 24 hours at most. None
    for a single run, and where the provider sets no lifetime or none is known."""

    @computed_field  # type: ignore[prop-decorator]
    @property
    def has_verdict(self) -> bool:
        """False when the verifier or sandbox failed instead of judging the solution.

        That is any ``error_type`` other than a model fault (see ``MODEL_FAULT_ERRORS``),
        or the verifier-error exit code 2. The score is then 0.0 but means nothing, so it
        is serialized: a client reading the JSON never takes that 0 for a grade.
        """
        return is_verdict(self.exit_code, self.error_type)

    @property
    def passed_from_score(self) -> bool:
        """Whether the verifier returned a dict without ``passed``, so that DeepGym took it from
        the score (see :mod:`deepgym.verifier_template`)."""
        return (self.metrics or {}).get('passed_from') == 'score'


class Observation(BaseModel):
    """Represent what the agent sees at each step."""

    content: str
    """Text content (stdout, page content, file listing, etc.)."""

    step: int
    """Current step number."""

    done: bool = False
    """Whether the episode is finished."""

    screenshot: str | None = None
    """Base64-encoded PNG of the desktop, at display resolution (desktop sessions only)."""

    metadata: dict[str, Any] | None = None
    """Optional structured metadata for the observation."""


def decode_screenshot(screenshot: str) -> bytes:
    """Return the bytes of a base64 :attr:`Observation.screenshot`.

    Raises:
        binascii.Error: If it isn't valid base64, as when it holds a character that isn't ASCII.
    """
    # b64decode raises a plain ValueError for a str holding a character that isn't ASCII;
    # encoded, such a character is a '?', which it refuses with binascii.Error like any other.
    return base64.b64decode(screenshot.encode('ascii', 'replace'), validate=True)


ShellActionType = Literal['code', 'bash', 'write_file']
GuiActionType = Literal[
    'click',
    'double_click',
    'right_click',
    'move',
    'drag',
    'type',
    'key',
    'scroll',
    'screenshot',
    'wait',
]
ActionType = Literal[ShellActionType, GuiActionType, 'done', 'cli', 'tool']

GUI_ACTIONS: frozenset[GuiActionType] = frozenset(get_args(GuiActionType))
NON_ACTING: frozenset[ActionType] = frozenset({'done', 'screenshot', 'wait'})
"""The actions that send nothing to the sandbox."""

_POINTER_ACTIONS = frozenset({'click', 'double_click', 'right_click', 'move', 'scroll', 'drag'})
_TEXT_ACTIONS = frozenset({'type', 'key'})
_SCROLL_DIRECTIONS = frozenset({'up', 'down', 'left', 'right'})


WholeText = Annotated[str, BeforeValidator(whole_text)]
"""An answer's or an agent's text, with U+FFFD for each half a character (a lone surrogate, such
as half an emoji), which UTF-8 can't hold: so a sandbox runs the text that the trace shows. It is
replaced first, as pydantic refuses such a text for a field with a length limit."""


class Action(BaseModel):
    """Represent an agent action.

    Shell actions (code, bash, write_file) run in the session work directory.
    GUI actions drive the desktop; coordinates are screenshot pixels.
    Tool actions call one of the environment's declared API tools (see :mod:`deepgym.tools`).
    """

    action_type: ActionType = 'code'
    """What to do. ``done`` ends the episode."""

    content: WholeText = ''
    """Code, shell command, file contents, text to type, key chord ('ctrl+s'),
    scroll direction (up/down/left/right), or with ``done`` the agent's final reply."""

    events: tuple[dict[str, JsonValue], ...] = ()
    """Nested CLI stdout events, recorded once after execution; never replayed as actions."""

    x: int | None = Field(default=None, ge=0)
    """Pointer x for click/move/scroll, or drag start."""

    y: int | None = Field(default=None, ge=0)
    """Pointer y for click/move/scroll, or drag start."""

    to_x: int | None = Field(default=None, ge=0)
    """Drag end x."""

    to_y: int | None = Field(default=None, ge=0)
    """Drag end y."""

    path: WholeText | None = None
    """Target path for write_file, relative to the work directory."""

    amount: int = Field(default=1, ge=1, le=60)
    """Scroll clicks, or seconds for wait."""

    tool: WholeText | None = None
    """Name of the declared tool a tool action calls."""

    arguments: Annotated[dict[str, JsonValue], AfterValidator(whole_json)] = Field(
        default_factory=dict
    )
    """A tool action's arguments; the session checks them against the tool's routes."""

    @model_validator(mode='after')
    def check_arguments(self) -> Action:
        """Reject actions missing the arguments their type needs."""
        kind = self.action_type
        if kind in _POINTER_ACTIONS and (self.x is None or self.y is None):
            raise ValueError(f'{kind} needs x and y')
        if kind == 'drag' and (self.to_x is None or self.to_y is None):
            raise ValueError('drag needs to_x and to_y')
        if kind == 'scroll' and self.content not in _SCROLL_DIRECTIONS:
            raise ValueError(f'scroll content must be one of {sorted(_SCROLL_DIRECTIONS)}')
        if kind in _TEXT_ACTIONS and not self.content:
            raise ValueError(f'{kind} needs content')
        if kind == 'tool' and not self.tool:
            raise ValueError('tool needs the name of a declared tool')
        if '\0' not in (self.path or ''):
            self.check_path()
        return self

    def check_path(self) -> None:
        """Refuse a write_file whose path names nothing inside the work directory. A session asks
        this before it acts. An action can be made with a null byte in its path all the same, as
        the trace of an older version may hold one and still has to be read.

        Raises:
            ValueError: In words for the agent.
        """
        if self.action_type == 'write_file' and not stays_inside(self.path or ''):
            raise ValueError(f'write_file needs {_INSIDE}')


class HarborConditions(BaseModel):
    """The effective agent identity, public internet access and process context."""

    model_config = ConfigDict(frozen=True)
    agent_user: str = Field(
        pattern=r'^[a-zA-Z_0-9][a-zA-Z_0-9.-]*(?::[a-zA-Z_0-9][a-zA-Z_0-9.-]*)?$'
    )
    agent_network: bool
    process_context: Literal['vm', 'isolated', 'sandbox']
    """VM account, private agent PID and mount namespaces, or the provider sandbox alone."""
    snapshot_mode: Literal['full'] | None = None
    time_limit: Literal['agent.timeout_sec', 'Budget.max_seconds'] | None = None
    """The deadline that stopped a CLI run, if either deadline did."""


def of_harbor(result: RunResult) -> bool:
    """Whether *result* graded a Harbor task. Its reward is the one that the tests wrote. Its cases
    only tell what they reported: the answer's code runs beside the tests and could write that
    too, so nothing that pays or decides may take a case for more than that."""
    return 'process_context' in (result.metrics or {})


class Trajectory(HiddenKept):
    """Record of a complete multi-turn episode."""

    harbor: HarborConditions | None = None

    steps: list[tuple[Observation, Action]] = Field(default_factory=list)
    """Sequence of (observation, action) pairs."""

    final_observation: Observation | None = None
    """The last observation after the final action or termination."""

    total_reward: float = 0.0
    """Cumulative reward for the episode."""

    step_rewards: list[float] = Field(default_factory=list)
    """Per-step reward values. A step whose verifier gave no verdict ends the episode
    without one, so a failed episode has one reward fewer than steps."""

    step_verified: bool | None = None
    """Whether the episode had a step verifier to grade its steps. False means it had none:
    every value in ``step_rewards`` is a placeholder 0, not a reward, and ``total_reward``
    is their sum. None means the trajectory does not say (built by hand, or by an older
    deepgym): its rewards are taken as recorded."""


class VolumeMount(BaseModel):
    """One provider volume mounted at an absolute path inside the sandbox."""

    model_config = ConfigDict(frozen=True, extra='forbid')
    volume_id: str = Field(min_length=1)
    mount_path: str = Field(pattern=r'^/')
    subpath: str | None = None


class MultiTurnEnvironment(WarnsOfUnknownFields):
    """Define a multi-turn environment where agents take multiple steps.

    One episode runs in one live sandbox: files are written, setup runs,
    the agent acts step by step, then the final verifier inspects the state.
    """

    name: str | None = None
    """Optional stable environment identifier used for routing and reporting."""

    task: str
    """The task description / prompt presented to the agent."""

    files: dict[str, FileContent] = Field(default_factory=dict)
    """Files written into the work directory before setup (relative path without ``..`` ->
    content): text, or bytes for a file that is not text (see
    :data:`~deepgym.file_content.FileContent`)."""

    setup_script: str = ''
    """Bash run in the work directory after files are written (start servers, open apps);
    PowerShell on a Windows desktop (``os='windows'``)."""

    root_service_start: str = ''
    """Trusted image service startup, as root in the offline namespace before desktop/setup.
    Uses setup_timeout. Only SandboxBackend supports it; never accept this from an agent.
    The command must start the service itself and exit non-zero if readiness fails.
    """

    volumes: tuple[VolumeMount, ...] = ()
    """Provider volumes mounted into the sandbox (Daytona), for evidence too large for the image,
    such as attachment files. Trusted environment configuration only; never accept from an agent.
    A volume is shared and outlives each sandbox, so whatever one episode writes, the next reads:
    mount it where untrusted processes cannot write (e.g. a root-only path re-exposed through a
    read-only bind mount in root_service_start) and check its contents against a pinned manifest."""

    cli_provider_egress: bool = Field(default=False, strict=True)
    """Opt in to sandbox-level egress for the trusted CLI provider proxy. Daytona opens the
    sandbox's network; Modal and E2B allow only the model providers' hosts
    (:data:`~deepgym.cli_runtime.CLI_EGRESS_HOSTS`) and block everything else.
    Agent commands, root service startup and verification remain in the offline namespace.
    Other trusted root processes outside that namespace also gain network access.
    """

    cli_web_search: bool = Field(default=False, strict=True)
    """Let a CLI agent keep its web search tool (Claude Code's WebSearch, Codex's web tool).
    The provider runs the search, so it passes the sandbox's network rule and can find an
    answer that is on the web. Left off, the session starts the CLI without the tool.
    """

    setup_code: str = ''
    """Python run after setup_script. Its output is the first observation."""

    step_verifier_code: str = ''
    """Optional verifier run after each step (for intermediate rewards)."""

    final_verifier_code: str = ''
    """Verifier run at the end to compute final score."""

    stop_agent_before_grading: bool = Field(default=False, strict=True)
    """Kill every process the agent left running before the final verifier, so none can
    change what it grades or starve it. For a Linux env graded only on files the agent wrote:
    :func:`deepgym.session_env.as_session_env` sets it. Leave it off when the verifier grades
    a service the agent started. See :meth:`deepgym.session.Session.score`."""

    max_steps: int | None = Field(default=None, ge=1)
    """Steps after which the episode ends; None (the default) sets no limit, so an agent's
    run is bounded only by what its caller sets (its ``Budget``). An episode that ends at
    this limit without the agent ending it is graded with ``truncated`` set."""

    timeout_per_step: int = Field(default=30, ge=1)
    """Timeout per individual step in seconds."""

    setup_timeout: int = Field(default=120, ge=1)
    """Timeout for setup_script and setup_code each, in seconds (desktop apps boot slowly)."""

    allowed_actions: frozenset[ActionType] = frozenset({'code', 'bash', 'write_file', 'done'})
    """Action types the agent may use. Anything else is rejected."""

    tools: tuple[HttpTool, ...] = ()
    """API tools that tool actions call, run in the sandbox's offline namespace (see
    :mod:`deepgym.tools`). Trusted environment configuration only; never accept from an agent.
    Declaring any needs allowed_actions to be exactly ``tool`` and ``done``: a tool-calling
    agent ends the episode only by an explicit ``done``, and no shell, file or GUI action
    runs as the agent user beside the tool runner, which holds the tools' credentials."""

    root_tool_settle: str = ''
    """Trusted reconciliation of the tool writes an episode sent: the app may still apply
    one after answering it (a queued job) or after its runner was stopped. Runs before the
    final verifier whenever a write may have reached the app, as root in the offline
    namespace (as the session user on LocalBackend, which isolates nothing), with
    setup_timeout. It must exit 0 only once the app has applied or abandoned every request
    it received: stop its server, wait for its queue to drain, or check the writes in its
    database. Without it, or if it fails, the episode gets no verdict, whatever its score.
    Never accept this from an agent."""

    desktop: bool = False
    """Start a desktop (Xvfb + xfce) and return screenshots. Needs Daytona or E2B."""

    snapshot: str | None = None
    """Daytona snapshot to boot. None uses Daytona's default image (has xfce + Chromium).
    A Windows snapshot can only be taken of a stopped VM: see
    :func:`~deepgym.sandboxes.daytona.windows_snapshot.save_snapshot`."""

    image: str | None = None
    """Image to boot the sandbox from; see :attr:`Environment.image`."""

    os: Literal['linux', 'windows'] = 'linux'
    """The sandbox's operating system. ``'windows'`` boots the Daytona Windows desktop that
    ``snapshot`` names, a fresh one each episode, with GUI actions only and ``setup_script``
    in PowerShell. ``score()`` stops the agent for good and runs the final verifier in a fresh
    Linux sandbox, over the work directory (``C:\\deepgym``) as the agent left it, so call it
    once, after the last step. See
    :class:`~deepgym.windows_session.WindowsBackend` for what that keeps of Linux's isolation
    and what it can't."""

    difficulty: Difficulty = 'unmeasured'
    """How hard the task is, in the words of its maker."""

    domain: str = 'agentic'
    """Task domain (e.g. browser, desktop, terminal)."""

    tags: list[str] = Field(default_factory=list)
    """Freeform tags for filtering and categorization."""

    type: Literal['multi-turn'] = 'multi-turn'
    """Environment type discriminator."""

    reference_actions: list[Action] | None = Field(default=None, exclude=True)
    """A scripted episode that should score 1.0 (the folder's reference_actions.json), for
    QA. Never serialized, so it reaches neither the agent nor a stored env."""

    _watched: bool = PrivateAttr(default=False)
    """Whether the final verifier's runtime reports which of the agent's files ran, for QA."""

    @model_validator(mode='after')
    def check_desktop_actions(self) -> MultiTurnEnvironment:
        """Reject GUI actions without a desktop, CLI egress without shell actions, and web
        search without CLI egress."""
        if not self.desktop and self.allowed_actions & GUI_ACTIONS:
            raise ValueError('GUI actions need desktop=True')
        if self.cli_provider_egress and not self.allowed_actions & {'bash', 'cli'}:
            raise ValueError('cli_provider_egress requires bash or cli in allowed_actions')
        if self.cli_web_search and not self.cli_provider_egress:
            raise ValueError('cli_web_search requires cli_provider_egress')
        return self

    @model_validator(mode='after')
    def check_files(self) -> MultiTurnEnvironment:
        """Refuse a starting file outside the work directory, reading its path as the
        sandbox's system does."""
        kind = PureWindowsPath if self.os == 'windows' else PurePosixPath
        for path in self.files:
            if not stays_inside(path, kind):
                raise ValueError(f'starting file {path!r} must be {_INSIDE}')
        return self

    @model_validator(mode='after')
    def check_windows(self) -> MultiTurnEnvironment:
        """Refuse on Windows what needs the Linux sandbox: Python in it (setup code, step
        verifiers), root apart from the agent (root_service_start, stopping the agent's
        processes before grading), volumes at POSIX paths, and every action but a GUI one."""
        if self.os == 'linux':
            return self
        if not self.desktop or not self.snapshot or self.image:
            raise ValueError(
                "os='windows' needs desktop=True and a Daytona Windows snapshot, not an image"
            )
        fields = (
            'setup_code',
            'step_verifier_code',
            'root_service_start',
            'stop_agent_before_grading',
            'volumes',
        )
        if refused := [name for name in fields if getattr(self, name)]:
            raise ValueError(f"os='windows' can't run {', '.join(refused)}")
        if others := self.allowed_actions - {*GUI_ACTIONS, 'done'}:
            raise ValueError(f"os='windows' allows only GUI actions and done, not {sorted(others)}")
        return self

    @model_validator(mode='after')
    def check_tools(self) -> MultiTurnEnvironment:
        """Require unique tool names, tools exactly when tool actions are allowed, no other
        action beside them but done, and no step verifier beside tools that write."""
        names = [tool.name for tool in self.tools]
        if len(set(names)) != len(names):
            raise ValueError(f'tool names must be unique, got {names}')
        if self.tools and self.allowed_actions != {'tool', 'done'}:
            raise ValueError(
                'tools need allowed_actions to be exactly tool and done: no other action may '
                'run beside the tool runner and its credentials'
            )
        if 'tool' in self.allowed_actions and not self.tools:
            raise ValueError('tool actions need declared tools')
        if self.step_verifier_code and any(
            route.method != 'GET' for tool in self.tools for route in tool.routes
        ):
            raise ValueError(
                'a step verifier cannot run beside tools that write: their writes settle '
                'only once the episode ends (see root_tool_settle)'
            )
        return self


class VerdictTotals(BaseModel):
    """Totals over only the runs that got a verdict (``RunResult.has_verdict``).

    They sit next to the headline totals, which count a run without a verdict as a failed
    0, so a run that breaks its verifier or sandbox can never raise the headline.
    """

    no_verdict_count: int = 0
    """Runs whose verifier or sandbox failed instead of judging them."""
    judged_count: int = 0
    """Runs with a verdict."""
    judged_pass_rate: float = 0.0
    """Fraction of the judged runs that passed; 0.0 if none was judged."""
    judged_mean_score: float = 0.0
    """Mean score of the judged runs; 0.0 if none was judged."""


class BatchResult(VerdictTotals):
    """Aggregate results from running multiple solutions against one environment."""

    results: list[RunResult]
    total: int
    passed: int
    """Runs judged as passed."""
    failed: int
    """Every other run: judged as failed, or without a verdict."""
    avg_score: float
    """Mean score over every run, a run without a verdict counting 0."""
    execution_time_ms: float
    """Total wall-clock time for the entire batch."""


class EvalResult(VerdictTotals):
    """Results from evaluating a model against an entire suite."""

    suite: str
    """Name of the evaluation suite."""

    model_name: str
    """Identifier for the model being evaluated."""

    pass_rate: float
    """Fraction of all tasks passed (0.0 - 1.0); a task without a verdict counts as failed."""

    results: list[RunResult]
    total: int
    passed: int
    """Tasks judged as passed."""
    avg_score: float
    """Mean score over every task, a task without a verdict counting 0."""

    env_names: list[str] | None = None
    """Environment of each entry in ``results``, in the same (suite) order."""


# ---------------------------------------------------------------------------
# Job models (async job execution)
# ---------------------------------------------------------------------------


class JobStatus(str, Enum):
    """Status of an async job."""

    queued = 'queued'
    starting = 'starting'
    running = 'running'
    scoring = 'scoring'
    completed = 'completed'
    failed = 'failed'
    cancelled = 'cancelled'


class Job(BaseModel):
    """Represent an async single-run job."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    status: JobStatus = JobStatus.queued
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    result: RunResult | None = None
    error: str | None = None


class BatchJob(BaseModel):
    """Represent an async batch-run job."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    status: JobStatus = JobStatus.queued
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    total: int = 0
    completed_count: int = 0
    result: BatchResult | None = None
    error: str | None = None
