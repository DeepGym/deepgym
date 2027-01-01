"""Versioned trace schema: one graded agent episode with its provenance.

A :class:`Trace` is what an episode leaves behind for training: where it ran
(environment, verifier and image fingerprints, deepgym version and commit, provider),
who acted (agent, model and sampling config, as the caller describes them), every step
(the action, the model messages behind it, what came back, the step reward and its
verifier output) and every grade, the last of them the verdict.

Schema 1.1 added the deepgym commit, the image digest the provider resolved (or why
there is none) and every grade but the last. Schema 1.2 added each step's provider token
usage and its cost, and the usage of model calls that led to no action. Schema 1.3 added
the agent's final reply. Schema 1.4 added the model messages no step followed. Schema 1.5
added the models a CLI agent's replies came from. Schema 1.6 added which weight version
wrote each message. Schema 1.7 added the files a desktop episode changed on disk. Traces
written under an earlier schema still load, with the later
fields empty.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import operator
from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Annotated, Literal

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    JsonValue,
    SerializerFunctionWrapHandler,
    computed_field,
    model_serializer,
    model_validator,
)
from pydantic_core import to_json

from deepgym.file_listing import ChangedFile
from deepgym.models import (
    DIFFICULTIES,
    FINGERPRINT,
    Action,
    Environment,
    HarborConditions,
    MultiTurnEnvironment,
    Observation,
    RunResult,
    Trajectory,
    WholeText,
    stated_difficulty,
)
from deepgym.sandboxes import SandboxImage
from deepgym.traces.cli_turns import trace_turns

TRACE_SCHEMA_VERSION = '1.7'

NOT_RESOLVED = 'not resolved: no sandbox reported which image it booted'

TRACE_ID_PATTERN = r'^[A-Za-z0-9_-]{1,64}$'
"""What a trace id may be: safe as a file name, which ATIF exports and trace files use."""

SamplingValue = str | int | FiniteFloat | bool | None

Usd = Annotated[FiniteFloat, Field(ge=0)]
"""An amount in US dollars: finite and not negative."""

MessageRole = Literal['system', 'user', 'assistant', 'tool']


def sha256_text(text: str) -> str:
    """Return the hex SHA-256 of *text* encoded as UTF-8."""
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def json_text(value: object, *, indent: int | None = None) -> str:
    """Serialize *value*, models included, as strict JSON: NaN and infinities become null.

    Verifier output can carry NaN, which ``json.dumps`` writes as the invalid token ``NaN``.
    """
    return to_json(value, indent=indent, inf_nan_mode='null').decode()


def environment_sha256(env: MultiTurnEnvironment | Environment) -> str:
    """Fingerprint everything that defines *env*: task, files, setup, verifiers, limits.

    Fields left at their defaults are omitted, so adding a new field with a default
    doesn't change existing fingerprints; ``type`` is always kept, because subclasses
    have different defaults. Keys and the action set are sorted, so the hash doesn't
    depend on dict order or string hash seeds.

    Files count by content, not path (see :data:`~deepgym.models.FINGERPRINT`): a verifier
    read from a file by its source, and a Harbor task by its tests, solution and, when it
    builds its image, its ``environment/`` folder. Not covered: the files under a
    Terminal-Bench ``task_root`` or CyberGym ``artifacts``, which count by path only.

    A difficulty counts if somebody stated it, as it always did, but not ``medium``: until 0.8.23
    each environment had that by itself. Nor does that of a Harbor task, which nobody read then.

    Raises:
        PydanticSerializationError: If a file the environment names can't be read, or a
            Harbor build context links outside its folder; the original ``OSError`` or
            ``ValueError`` is its ``__cause__``.
    """
    dump = env.model_dump(mode='json', exclude_defaults=True, context={FINGERPRINT: True})
    data = dump | {'type': env.type}
    data.pop('difficulty', None)
    if env.difficulty != 'medium' and 'harbor_task' not in data:
        data |= stated_difficulty(env)
    if 'allowed_actions' in data:
        data['allowed_actions'] = sorted(data['allowed_actions'])
    return sha256_text(json.dumps(data, sort_keys=True, separators=(',', ':')))


def sha256_with_each_word(env: MultiTurnEnvironment | Environment) -> list[list[str]]:
    """The fingerprints that *env* has with each word for its difficulty, in a list for each way in
    which it runs: as it is, and without its step limit, which a screen lifts."""
    ways = [env]
    if isinstance(env, MultiTurnEnvironment):
        ways.append(env.model_copy(update={'max_steps': None}))
    return [
        [environment_sha256(way.model_copy(update={'difficulty': word})) for word in DIFFICULTIES]
        for way in ways
    ]


class AgentMeta(BaseModel):
    """Who acted in an episode, as the caller describes it."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(min_length=1)
    """Agent system, e.g. 'react-shell'."""

    version: str | None = None
    """Agent system version."""

    model: str | None = None
    """Model id the agent called, e.g. 'Qwen/Qwen3-8B'."""

    served_models: tuple[str, ...] = ()
    """Model ids the replies named as their authors, each once, in order of first
    appearance: an API agent reads them from each response, a CLI agent from the CLI's
    output. Empty when none was named, for agents that don't report them, and in traces
    before schema 1.5. A CLI agent's reply from another model than the one requested ends
    the episode, without a verdict (``error_type`` ``model_mismatch``) only where nothing the
    policy did can be behind it (see :meth:`deepgym.agents.cli_events.CliEvents.finish`)."""

    sampling: dict[str, SamplingValue] = Field(default_factory=dict)
    """Sampling config, e.g. {'temperature': 0.7, 'top_p': 0.95, 'max_tokens': 2048}."""


class EnvFingerprint(BaseModel):
    """Which environment an episode ran, by name and by content hash."""

    model_config = ConfigDict(frozen=True)

    name: str | None = None
    variant: int | None = None
    """Registry variant (``load_environment(name, variant=...)``), if any."""

    seed: int | None = None
    """Episode seed supplied by the caller, if any."""

    environment_sha256: str
    """Hash of the whole environment definition (see :func:`environment_sha256`)."""

    task_sha256: str
    verifier_sha256: str
    """Hash of the final verifier's source."""

    step_verifier_sha256: str | None = None
    reference_sha256: str | None = None
    """Hash of the reference solution the caller supplied, if any."""

    image: str | None = None
    """The image the sandbox booted (its tag, snapshot or template), as the provider names it."""

    image_digest: str | None = None
    """Content digest (``sha256:...``) of that image, as the provider resolved it; before
    the sandbox boots (:meth:`of`), the digest the environment's image reference pins."""

    digest_unavailable: str | None = None
    """Why there is no ``image_digest``; traces before schema 1.1 have neither."""

    snapshot: str | None = None

    @classmethod
    def of(
        cls,
        env: Environment | MultiTurnEnvironment,
        *,
        variant: int | None = None,
        seed: int | None = None,
        reference: str | None = None,
    ) -> EnvFingerprint:
        """Fingerprint *env*.

        Args:
            env: The environment the episode runs.
            variant: Registry variant it was loaded with.
            seed: Episode seed, if the caller uses one.
            reference: Reference solution source, hashed when given.

        Returns:
            The environment's fingerprint. Its image is the environment's own until
            :meth:`booted` says what the sandbox booted.
        """
        image = env.image
        digest = image.rpartition('@')[2] if image and '@' in image else None
        multi_turn = isinstance(env, MultiTurnEnvironment)
        step_verifier = env.step_verifier_code if multi_turn else ''
        return cls(
            name=env.name,
            variant=variant,
            seed=seed,
            environment_sha256=environment_sha256(env),
            task_sha256=sha256_text(env.task),
            verifier_sha256=sha256_text(
                env.final_verifier_code if multi_turn else env.verifier_source
            ),
            step_verifier_sha256=sha256_text(step_verifier) if step_verifier else None,
            reference_sha256=None if reference is None else sha256_text(reference),
            image=image,
            image_digest=digest,
            digest_unavailable=None if digest else NOT_RESOLVED,
            snapshot=env.snapshot,
        )

    def booted(self, image: SandboxImage) -> EnvFingerprint:
        """Return this fingerprint with the image its sandbox booted, as the provider reports it.

        Only the provider can tell a digest is what booted: an image it built from a
        pinned reference is another image, so the pinned digest never stands in.
        """
        unavailable = None if image.digest else image.unavailable or NOT_RESOLVED
        return self.model_copy(
            update={
                'image': image.name,
                'image_digest': image.digest,
                'digest_unavailable': unavailable,
            }
        )


class Provenance(BaseModel):
    """Where, how and by whom an episode was produced."""

    model_config = ConfigDict(frozen=True)

    env: EnvFingerprint
    harbor: HarborConditions | None = None
    agent: AgentMeta
    provider: str
    """Where the episode ran: 'local', 'daytona', 'docker', ..."""

    deepgym_version: str
    deepgym_commit: str | None = None
    """Git commit of the deepgym checkout that ran the episode (see
    :func:`deepgym.traces.checkout.deepgym_checkout`); None when it ran from an installed
    package, and in traces before schema 1.1."""

    deepgym_dirty: bool | None = None
    """Whether the files of the deepgym package folder differed from the commit, or had
    changed since deepgym was imported; None without a commit."""

    started_at: AwareDatetime

    @model_serializer(mode='wrap')
    def _serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        """Preserve the exact export and hash of traces without Harbor metadata."""
        fields = handler(self)
        if self.harbor is None:
            fields.pop('harbor', None)
        return fields


class TraceMessage(BaseModel):
    """One model message, optionally with the token ids and logprobs the model produced and
    the weight version that wrote it."""

    model_config = ConfigDict(frozen=True)

    role: MessageRole
    content: WholeText
    token_ids: tuple[int, ...] | None = None
    logprobs: tuple[FiniteFloat, ...] | None = None
    weight_version: str | None = Field(default=None, min_length=1)
    """Which version of the model's weights wrote the message, as the caller names it (a
    checkpoint, a training step): a sampler whose weights change while it runs writes one
    episode with several. When they change in the middle of a message, name the version that
    wrote its first token: versions per token are not recorded. None when not recorded (and
    in traces before schema 1.6)."""

    @model_validator(mode='after')
    def check_token_alignment(self) -> TraceMessage:
        """Reject token ids and logprobs of different lengths."""
        if (
            self.token_ids is not None
            and self.logprobs is not None
            and len(self.token_ids) != len(self.logprobs)
        ):
            raise ValueError('token_ids and logprobs must have the same length')
        return self


class Usage(BaseModel):
    """Provider-reported tokens in disjoint categories, each billed at its own rate.

    ``reasoning_tokens`` is the part of ``output_tokens`` the provider reports as reasoning,
    not a category of its own (so it is never priced twice); None when the provider doesn't
    report it, and in a sum when any part doesn't.
    """

    model_config = ConfigDict(frozen=True)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cache_read_tokens: int = Field(default=0, ge=0)
    cache_write_tokens: int = Field(default=0, ge=0)
    reasoning_tokens: int | None = Field(default=None, ge=0)

    def __add__(self, other: Usage) -> Usage:
        """Add *other* field by field; reasoning is None when either side's is unknown."""
        mine, theirs = self.reasoning_tokens, other.reasoning_tokens
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
            reasoning_tokens=None if mine is None or theirs is None else mine + theirs,
        )


def sum_usage(
    parts: Iterable[tuple[Usage | None, float | None]],
) -> tuple[Usage | None, float | None]:
    """Sum (usage, USD cost) pairs, leaving out those without usage.

    Returns:
        The total usage and cost: None for both when no pair has usage, and the cost None
        when a pair with usage has none, since part of the bill is then unknown.
    """
    reported = [(usage, cost) for usage, cost in parts if usage is not None]
    if not reported:
        return None, None
    costs = [cost for _, cost in reported if cost is not None]
    total = functools.reduce(operator.add, (usage for usage, _ in reported))
    return total, math.fsum(costs) if len(costs) == len(reported) else None


class TraceStep(BaseModel):
    """One agent action and what it produced."""

    model_config = ConfigDict(frozen=True)

    index: int = Field(ge=1)
    """1-based position in the trace, counting failed attempts."""

    action: Action
    messages: tuple[TraceMessage, ...] = ()
    """Model messages new at this step, ending with the assistant reply that produced the
    action: the prompt on the first step, the rendered observations and reply after that.
    Concatenated over all steps, then :attr:`Trace.unattached_messages`, they are the
    whole conversation. Since schema 1.1, empty on the second and later actions of one
    reply, which continue its turn (see :attr:`Trace.turns`); also empty when not
    supplied."""

    observation: Observation | None = None
    """What the action produced; None if it failed before producing anything."""

    applied: bool = True
    """Whether the session recorded the action as taken (it may have changed the sandbox,
    even if the step then failed); False if it was rejected."""

    reward: float | None = Field(default=None, ge=0.0, le=1.0)
    """Step verifier score; None without a step verifier, when the step failed, or when
    the step verifier reported its own failure (see :func:`deepgym.models.is_verdict`)."""

    step_verifier: dict[str, JsonValue] | None = None
    """The step verifier's parsed output (score, passed, details, ...)."""

    error: str | None = None
    """Why the step failed (rejected action, step verifier or sandbox error)."""

    timestamp: AwareDatetime
    duration_ms: float = Field(ge=0)

    usage: Usage | None = None
    """Provider-reported tokens of the model calls since the previous step, the reply that
    produced this action included; None when not reported (and in traces before schema
    1.2). The second and later actions of one reply have None: the reply's usage is on its
    first action only, so sums never count it twice."""

    cost_usd: Usd | None = None
    """What that usage cost in USD, from caller-supplied rates (the agents'
    ``TokenPrices``); None without them, never a guessed price."""

    @model_validator(mode='after')
    def check_cost_has_usage(self) -> TraceStep:
        """Reject a cost without the usage it was computed from."""
        if self.cost_usd is not None and self.usage is None:
            raise ValueError('cost_usd needs the usage it was computed from')
        return self

    @computed_field  # type: ignore[prop-decorator]
    @property
    def exit_code(self) -> int | None:
        """Exit code of a code or bash action."""
        if self.observation is None or not self.observation.metadata:
            return None
        return self.observation.metadata.get('exit_code')


class Trace(BaseModel):
    """A recorded episode: provenance, steps and the final verdict."""

    model_config = ConfigDict(frozen=True)

    schema_version: Literal['1.0', '1.1', '1.2', '1.3', '1.4', '1.5', '1.6', '1.7'] = (
        TRACE_SCHEMA_VERSION
    )
    trace_id: str = Field(pattern=TRACE_ID_PATTERN)
    task: str
    provenance: Provenance
    initial_observation: Observation | None = None
    steps: tuple[TraceStep, ...] = ()
    result: RunResult | None = None
    """The final verifier's last result, the verdict; None if the episode was never scored."""

    prior_results: tuple[RunResult, ...] = ()
    """Earlier results of the final verifier, oldest first, each replaced by a later grade
    of the same final state: the episode's grades are ``(*prior_results, result)``."""

    final_reply: str | None = None
    """The agent's final reply as the final verifier was given it at the last ``score()``
    (see ``Session.reply``), with its tool credentials redacted, as in tool results, and,
    as every text of a trace, the values that look like credentials (see
    ``docs/traces.md#credentials-in-traces``). A task graded on the reply can be graded
    again from it, unless the reply held such a value. Empty when the agent gave no reply;
    None when none was recorded: an episode never scored, a single-turn attempt (and in
    traces before schema 1.3)."""

    error: str | None = None
    """What ended the episode early, if anything did."""

    unattached_messages: tuple[TraceMessage, ...] = ()
    """Model messages no step followed, in order, after the last step's: a closing answer,
    a refusal, a reply cut off or one the provider failed, with what was sent since the
    last action (its result, a reminder). Empty when there were none (and in traces before
    schema 1.4)."""

    unattached_usage: Usage | None = None
    """Provider-reported tokens of model calls that led to no action, so are on no step: a
    closing answer, a refusal, a reply cut off or one after which a budget ran out. None
    when there were none (and in traces before schema 1.2)."""

    unattached_cost_usd: Usd | None = None
    """What that usage cost in USD: from caller-supplied rates (the agents' ``TokenPrices``)
    or a CLI's own reported total (Claude Code's ``total_cost_usd``); None without either."""

    usage_complete: bool = True
    """True when no model call was flagged incomplete. False when some call reported no
    usage, or only part of it (a failed request, a response cut off, an error that ended
    the run mid-call, an interrupted CLI run): token totals then count only what was
    reported, a lower bound, and the cost total is None."""

    files_changed: tuple[ChangedFile, ...] | None = None
    """The regular files under the agent's home and the work directory that were created,
    changed (another size or modification time) or deleted between the end of setup and the
    first scoring, sorted by path. Desktop episodes only. Empty when nothing changed; None
    when the files were not compared: not a desktop episode, never scored, a trace before
    schema 1.7, or the listing failed (see :attr:`files_unlisted`). No file contents are
    recorded."""

    files_unlisted: str | None = None
    """Why a desktop episode has no :attr:`files_changed`: the error that kept its files from
    being listed, after setup or before the first scoring. None when no listing failed."""

    finished_at: AwareDatetime | None = None

    @model_validator(mode='after')
    def check_step_order(self) -> Trace:
        """Reject steps that aren't numbered 1, 2, 3, ... in order."""
        if [step.index for step in self.steps] != list(range(1, len(self.steps) + 1)):
            raise ValueError('step indexes must run 1, 2, 3, ... in order')
        return self

    @model_validator(mode='after')
    def check_grades(self) -> Trace:
        """Reject earlier grades without a last one."""
        if self.prior_results and self.result is None:
            raise ValueError('prior_results need a final result')
        return self

    @model_validator(mode='after')
    def check_unattached_cost_has_usage(self) -> Trace:
        """Reject an unattached cost without the usage it was computed from."""
        if self.unattached_cost_usd is not None and self.unattached_usage is None:
            raise ValueError('unattached_cost_usd needs the usage it was computed from')
        return self

    @computed_field  # type: ignore[prop-decorator]
    @property
    def turns(self) -> list[list[int]]:
        """Step indexes by model turn: the actions one assistant reply produced, in order.

        Since schema 1.1 a step without messages belongs to the turn before it. One before
        any model messages, and any step of a 1.0 trace (where no messages meant none were
        recorded), is a group of its own.
        """
        turns: list[list[int]] = []
        for step in self.steps:
            continues = (
                self.schema_version != '1.0'
                and turns
                and not step.messages
                and self.steps[turns[-1][0] - 1].messages
            )
            if continues:
                turns[-1].append(step.index)
            else:
                turns.append([step.index])
        return turns

    @computed_field  # type: ignore[prop-decorator]
    @property
    def usage(self) -> Usage | None:
        """Token usage of the whole episode: the steps' and :attr:`unattached_usage`; None
        when none was reported, so unknown never reads as 0. A lower bound unless
        :attr:`usage_complete`."""
        return self._totals()[0]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def cost_usd(self) -> float | None:
        """USD cost of that usage, summing the steps' and the unattached cost (from
        ``TokenPrices``, or a CLI's own reported total such as Claude Code's
        ``total_cost_usd``); None without usage, when any part of it has no cost, or when not
        :attr:`usage_complete` (part of the bill is unknown)."""
        return self._totals()[1]

    def _totals(self) -> tuple[Usage | None, float | None]:
        parts = [(step.usage, step.cost_usd) for step in self.steps]
        usage, cost = sum_usage([*parts, (self.unattached_usage, self.unattached_cost_usd)])
        return usage, cost if self.usage_complete else None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def status(self) -> Literal['complete', 'incomplete']:
        """'complete' once the final verifier scored the episode, else 'incomplete'."""
        return 'incomplete' if self.result is None else 'complete'

    @computed_field  # type: ignore[prop-decorator]
    @property
    def has_verdict(self) -> bool:
        """Whether the final verifier judged the episode (see ``RunResult.has_verdict``)."""
        return self.result is not None and self.result.has_verdict

    @property
    def step_verified(self) -> bool:
        """Whether a step verifier graded the steps: the fingerprint names one, or a step kept
        its output or reward (an imported trace may lack the fingerprint). Without one, a
        step's 0 in :meth:`to_trajectory` is a placeholder, not a reward."""
        return self.provenance.env.step_verifier_sha256 is not None or any(
            step.step_verifier is not None or step.reward is not None for step in self.steps
        )

    @property
    def harbor(self) -> HarborConditions | None:
        """Only explicit provenance identifies the agent's run conditions."""
        return self.provenance.harbor

    def to_trajectory(self) -> Trajectory:
        """Return the episode as a session :class:`Trajectory`, for console replay.

        Its steps are the actions the session applied (rejected ones are left out), each
        with the last observation captured before it, as the session pairs them when a
        screenshot fails. The final observation is what the last action produced, even if
        the episode never ended, so a replay shows it; a session sets it only at the end.

        Rewards match a session's own trajectory: each step counts 0 when no step verifier
        graded the trace (:attr:`step_verified`, which the trajectory carries too), and a
        step that failed, or whose step verifier failed, has no step reward at all, so
        nothing is appended for it (it ended the episode without a verdict). Rewards stay on
        their own steps: older traces could go on past such a step, and their later rewards
        are left out rather than shifted onto earlier actions.
        """
        verified = self.step_verified
        applied = [step for step in self.steps if step.applied]
        if self.initial_observation is None or not applied:
            return Trajectory(
                final_observation=self.initial_observation,
                step_verified=verified,
                harbor=self.harbor,
            )
        pairs: list[tuple[Observation, Action]] = []
        shown = self.initial_observation
        for step in applied:
            pairs.append((shown, step.action))
            if step.observation is not None:
                shown = step.observation
        rewards: list[float] = []
        for step in applied:
            reward = step.reward if verified else None if step.error else 0.0
            if reward is None:
                break
            rewards.append(reward)
        return Trajectory(
            steps=pairs,
            harbor=self.harbor,
            final_observation=applied[-1].observation,
            # The session's running total: sum() rounds differently from Python 3.12 on.
            total_reward=functools.reduce(operator.add, rewards, 0.0),
            step_rewards=rewards,
            step_verified=verified,
        )


class TraceSummary(BaseModel):
    """A trace without its steps: who ran what, how far it got and its verdict.

    :func:`deepgym.traces.read_summary` reads one from a trace file without parsing the
    steps, which hold the screenshots, token ids and logprobs.
    """

    model_config = ConfigDict(frozen=True)

    trace_id: str = Field(pattern=TRACE_ID_PATTERN)
    provenance: Provenance
    steps: int = Field(ge=0)
    """Every action taken, rejected ones included (``len(Trace.steps)``)."""

    cli_turns: int | None = Field(default=None, ge=0)
    """How many turns the steps hold when each is a CLI run (``trace_turns`` in
    :mod:`deepgym.traces.cli_turns`): the steps the console lists for it. None when a step
    is not a CLI run, or there is none."""

    result: RunResult | None = None
    """The verdict, the final verifier's last result; None if the episode was never scored."""

    regrades: int = Field(ge=0)
    """How many earlier grades the verdict replaced (``len(Trace.prior_results)``)."""

    started: bool
    """Whether the first observation was recorded (``Trace.initial_observation``)."""

    error: str | None = None
    """What ended the episode early, if anything did."""

    finished_at: AwareDatetime | None = None

    @model_validator(mode='after')
    def check_grades(self) -> TraceSummary:
        """Reject earlier grades without a last one."""
        if self.regrades and self.result is None:
            raise ValueError('regrades need a final result')
        return self

    @classmethod
    def of(cls, trace: Trace) -> TraceSummary:
        """Return what :func:`deepgym.traces.read_summary` reads of *trace*'s file."""
        turns = trace_turns([step.action for step in trace.steps])
        return cls(
            trace_id=trace.trace_id,
            provenance=trace.provenance,
            steps=len(trace.steps),
            cli_turns=None if turns is None else len(turns),
            result=trace.result,
            regrades=len(trace.prior_results),
            started=trace.initial_observation is not None,
            error=trace.error,
            finished_at=trace.finished_at,
        )

    @property
    def has_verdict(self) -> bool:
        """Whether the final verifier judged the episode (see ``RunResult.has_verdict``)."""
        return self.result is not None and self.result.has_verdict


def check_unique_ids(traces: Sequence[Trace]) -> None:
    """Refuse traces that share an id: an export would keep one and silently drop the rest.

    Ids are compared ignoring case, because ATIF names files after them and macOS and
    Windows file systems ignore case.

    Raises:
        ValueError: If two traces have the same ``trace_id``, ignoring case.
    """
    ids = Counter(trace.trace_id.casefold() for trace in traces)
    repeated = [key for key, count in ids.items() if count > 1]
    if repeated:
        raise ValueError(f'Traces share ids {repeated}; keep one copy of each')
