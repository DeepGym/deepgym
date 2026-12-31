"""Agent contracts and shared, monotonic episode accounting."""

from __future__ import annotations

import logging
import math
import re
import time
from collections.abc import Collection, Mapping, Sequence
from typing import Annotated, Any, Literal, Protocol, get_args, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from deepgym.exceptions import DeepGymError, SessionClosedError, is_infrastructure_failure
from deepgym.models import Action, Observation, RunResult, ShellActionType, Trajectory
from deepgym.session import Session, StepResult
from deepgym.traces.capture import TracedSession
from deepgym.traces.redacted import redact_trajectory
from deepgym.traces.schema import TraceMessage, Usage, sum_usage
from deepgym.who_waits import agents_code

logger = logging.getLogger(__name__)

TerminationReason = Literal[
    'completed',
    'turn_budget',
    'time_budget',
    'cost_budget',
    'session_done',
    'refusal',
    'safety_check',
    'error',
    'provider_error',
    'setup_error',
    'output_limit',
    'model_mismatch',
    'token_limit',
]
"""Why an agent stopped. ``provider_error`` (the model or sandbox provider, or the network,
failed), ``setup_error`` (the harness never started the model: its CLI missing or
refused; or the model's server did not keep the response that a request goes on from) and
``model_mismatch`` (a CLI named another model than the one requested as the
author of a reply, where the policy can't be behind that: see
:meth:`~deepgym.agents.cli_events.CliEvents.finish`) are nothing the requested policy did,
so the episode gets no verdict (see
:meth:`BudgetTracker.result`). Every other reason is scored. A CLI run the provider's safety
system moved to another model is scored too (``safety_check``) once the first model output
has arrived, since the conversation set that off; before any output the task did, and it is
a ``model_mismatch`` (see :data:`TASK_TRIGGERS_SAFETY`) on the agent's first action, on a
later one ``error``, scored (see :meth:`~deepgym.agents.cli_events.CliEvents.finish`). A
Claude Code run the model refused
has the same boundary: ``refusal`` after the first model output, and before it a
``provider_error`` that names the task the same way. A run cut short at a bound is
graded with ``truncated`` set, so it shows as cut short rather than failed: a turn, time or
cost budget ran out; (``token_limit``) the provider ended a reply at a token limit, the
request's output maximum or the model's context window, and the run could not go on from
it; or (``output_limit``) a CLI run printed more than the host keeps (see
:data:`deepgym._cli_worker.OUTPUT_LIMIT_BYTES`), or a budget that stops at every reply the
provider cut (:attr:`Budget.stop_on_output_limit`) met one."""

CUT_SHORT: frozenset[TerminationReason] = frozenset(
    {'turn_budget', 'time_budget', 'cost_budget', 'output_limit', 'token_limit'}
)
"""Reasons a run was cut short at a bound; it is graded with ``truncated`` set."""

TASK_TRIGGERS_SAFETY = 'Task triggers provider safety'
"""Starts the error of an episode the provider's safety system stopped before the first
model output: any reasoning, message or action. The task itself set it off, so the episode
gets no verdict and the gym's owner should look at the task. A Codex run a reroute or a block
stopped so keeps that only on the agent's first action; on a later one it ends as ``error``,
scored (see :meth:`~deepgym.agents.cli_events.CliEvents.finish`)."""

SAFETY_BLOCK_CODES = ('cyber_policy', 'bio_policy', 'misalignment_policy_violation')
"""The error codes OpenAI gives a request its safety system blocked, for cybersecurity, for
biology and for what the agent did: in a failed response, a refused request (HTTP 400, or 403
for the agent's actions) or an error event of a stream."""


def safety_block(
    why: str, *, answered: bool
) -> tuple[Literal['safety_check', 'provider_error'], str]:
    """How a run ends whose request the provider's safety system blocked, and its error.

    What decides is the first model output: any reasoning, message or action. Once it arrived
    (*answered*), the conversation set the block off, often the policy's own calls: the run is
    scored as it stands (``safety_check``), like a refusal. Before it the task itself did:
    ``provider_error``, and :data:`TASK_TRIGGERS_SAFETY` before *why*.
    """
    if answered:
        return 'safety_check', why
    return 'provider_error', f'{TASK_TRIGGERS_SAFETY}: {why}'


ACCOUNT_ERRORS = frozenset(
    {
        'insufficient_quota',
        'credit_balance_exhausted',
        'billing_hard_limit_reached',
        'organization_usage_limit_exceeded',
        'organization_spend_limit_exceeded',
        'project_spend_limit_exceeded',
        'api_key_spend_limit_exceeded',
    }
)
"""What OpenAI names a call it refused for the account's credit or a spend limit."""

# What a provider names any other failure of its own, or a refusal of our key or payment. An
# error inside a stream comes under the stream's 200, so its name is all there is.
_PROVIDER_ERRORS = ACCOUNT_ERRORS | {
    # Anthropic's types.
    'api_error',
    'authentication_error',
    'billing_error',
    'overloaded_error',
    'permission_error',
    'rate_limit_error',
    'timeout_error',
    # OpenAI's types and codes.
    'rate_limit_exceeded',
    'requests',
    'server_error',
    'server_is_overloaded',
    'service_unavailable_error',
    'slow_down',
    'tokens',
}
SPEND_LIMIT_WORDS = r'You have reached your specified (?:workspace )?API usage limits'
"""How Anthropic's message starts for an account over a spend limit its owner set (a pattern). It
comes as an HTTP 400 of the type of any bad request, and so does one for an account with no
credit."""

_ACCOUNT_WORDS = re.compile(rf'Your credit balance is too low|{SPEND_LIMIT_WORDS}')


def error_is_named(error: Mapping[str, Any], names: Collection[str]) -> bool:
    """Whether the ``type`` or ``code`` of a provider's *error* is one of *names*."""
    found = (error.get('type'), error.get('code'))
    return any(isinstance(name, str) and name in names for name in found)


def provider_failed(exc: BaseException) -> bool:
    """Whether *exc* is the provider's or the network's failure rather than the policy's.

    That is a failure :func:`~deepgym.exceptions.is_infrastructure_failure` names (transport,
    5xx, 429, our credentials or payment refused), a provider error body naming one of its own
    failures or refusing our account, which a stream reports mid-way under a 200 status, or a
    model call that failed with an HTTP 408 or 409: both SDKs send that one again, as they do
    one that met a rate limit.
    """
    body = getattr(exc, 'body', None)
    error = body.get('error', body) if isinstance(body, dict) else None
    if isinstance(error, dict) and (
        error_is_named(error, _PROVIDER_ERRORS) or _ACCOUNT_WORDS.match(str(error.get('message')))
    ):
        return True
    of_a_model_call = type(exc).__module__.startswith(('openai', 'anthropic'))
    if of_a_model_call and getattr(exc, 'status_code', None) in (408, 409):
        return True
    return is_infrastructure_failure(exc)


class Budget(BaseModel):
    """Bound episode work; USD limits stop new calls after reported spend reaches the cap.

    Nothing is limited unless you set it. An in-flight response can exceed the USD limit.
    Provider billing and model-readable CLI credentials cannot be hard-capped by this
    local accounting mechanism.
    """

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)
    max_turns: int | None = Field(default=None, ge=1)  # None: no turn limit
    max_seconds: float | None = Field(default=None, gt=0)  # None: no wall-clock limit
    max_cost_usd: float | None = Field(default=None, ge=0)
    stop_on_output_limit: bool = False
    """Stop before acting on any response cut short by the provider, even mid-episode: the
    run ends as ``output_limit``. Without it, a run stops only at a cut response it cannot
    go on from, as ``token_limit``."""


class Cost(BaseModel):
    """Report USD with its measurement or estimation provenance; None means unknown."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)
    usd: float | None = Field(default=None, ge=0)
    provenance: str = Field(default='unavailable', min_length=1)


MAX_USD_PER_MILLION = 10_000
"""The highest rate ``TokenPrices`` takes. No list price comes near it: it stops a typo, and a
rate so high that pricing a reply overflows after the paid model call and loses its trace."""

_UsdPerMillion = Annotated[float, Field(ge=0, le=MAX_USD_PER_MILLION)]
"""A rate in USD per million tokens, from 0 to ``MAX_USD_PER_MILLION``: one type, so every rate
has the same bounds."""


class TokenPrices(BaseModel):
    """Supply model-specific USD rates per million tokens and their dated source.

    Rates are caller-supplied, never silently inferred from a mutable model alias.
    Cache prices are required so cached tokens cannot become silently free. A rate is a
    number from 0 to ``MAX_USD_PER_MILLION``, never a bool or a number written as text, and
    an unknown key is refused rather than dropped.
    """

    model_config = ConfigDict(frozen=True, allow_inf_nan=False, strict=True, extra='forbid')
    input_per_million: _UsdPerMillion
    output_per_million: _UsdPerMillion
    cache_read_per_million: _UsdPerMillion
    cache_write_per_million: _UsdPerMillion
    source: str = Field(min_length=1)

    def estimate(self, usage: Usage) -> Cost:
        """Calculate cost from provider usage and caller-supplied rates."""
        total = (
            usage.input_tokens * self.input_per_million
            + usage.output_tokens * self.output_per_million
            + usage.cache_read_tokens * self.cache_read_per_million
            + usage.cache_write_tokens * self.cache_write_per_million
        ) / 1_000_000
        return Cost(usd=total, provenance=f'provider token usage * caller rates: {self.source}')


class AgentResult(BaseModel):
    """Return the observed trajectory and accounting, without grading or closing it."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)
    trajectory: Trajectory
    usage: Usage = Field(default_factory=Usage)
    cost: Cost = Field(default_factory=Cost)
    termination_reason: TerminationReason
    turns: int = Field(default=0, ge=0)
    elapsed_seconds: float = Field(default=0, ge=0)
    final_text: str = ''
    error: str | None = None
    cli_version: str | None = None
    """Installed CLI version observed by the sandbox supervisor via --version."""
    served_models: tuple[str | None, ...] = ()
    """API model identifier on each response, including missing identifiers."""
    messages: tuple[TraceMessage, ...] = ()
    """Every model message exchanged with the provider, for agents that record them (the
    API tool and computer agents): the system prompt, the task, each full response with its
    usage, and each tool result, without screenshots. Complete however the run ended; empty
    for other agents. These agents redact it, ``final_text`` and ``error`` as one trace
    event is redacted (see :meth:`.episode.Episode.result`); the session got the reply
    whole."""
    replied: bool = False
    """Whether the agent gave the session its reply itself, as the agents here do: then
    :func:`play_episode` gives it no copy of ``final_text``, which these agents redact. A
    field, so a result rebuilt from its dump keeps it."""


@runtime_checkable
class Agent(Protocol):
    """Drive an already-started session; its caller owns scoring and cleanup."""

    def run(
        self, session: Session, initial: Observation, *, task: str, budget: Budget
    ) -> AgentResult:
        """Execute the task within budget and return observed work."""
        ...


def play_episode(
    session: Session | TracedSession, agent: Agent, *, task: str, budget: Budget
) -> tuple[AgentResult, RunResult]:
    """Start *session*, let *agent* work on *task*, then grade the state it left.

    An agent that stopped through nothing the policy did (``provider_error``,
    ``setup_error``, ``model_mismatch``) gets no verdict, whichever agent it is; one cut
    short at a bound (:data:`CUT_SHORT`) is graded with ``truncated`` set. Its
    ``final_text`` is the reply the final verifier reads (see :meth:`Session.reply`), given
    after any earlier reply, unless the agent gave it already (:attr:`AgentResult.replied`):
    the agents here give the reply that way, as their ``final_text`` is redacted. A trace keeps
    the agent's error, if it has one. The caller closes *session*.

    Args:
        session: An unstarted session, or a traced one to record the episode.
        agent: The agent harness.
        task: The task given to the agent.
        budget: The agent's limits.

    Returns:
        The agent's result and the final grade.
    """
    initial = session.start()
    result = agents_code(agent.run, session, initial, task=task, budget=budget)
    reason = result.termination_reason
    if result.error and isinstance(session, TracedSession):
        session.record_error(result.error)
    if result.final_text and not result.replied:  # any Agent, not only ours
        session.reply(result.final_text)
    if reason in ('provider_error', 'setup_error', 'model_mismatch'):  # any Agent, not only ours
        session.abandon(reason, result.error or reason)
    elif reason in CUT_SHORT:
        session.cut_short()
    return result, session.score()


class BudgetExceeded(DeepGymError):  # noqa: N818 - control-flow signal, like StopIteration
    """Signal that no further provider calls or actions are permitted."""

    def __init__(self, reason: TerminationReason) -> None:
        super().__init__(reason)
        self.reason = reason


class BudgetTracker:
    """Share cumulative accounting across every turn, including failed calls.

    Check before calls and actions, and after responses. SDK request timeouts use
    remaining wall time; Session propagates remaining deadlines to backend operations.
    SDK transport timeouts alone do not guarantee an absolute response deadline.
    """

    def __init__(self, budget: Budget) -> None:
        self.budget = budget
        self.started = time.monotonic()
        self.turns = 0
        self.served_models: list[str | None] = []
        self.usage = Usage(reasoning_tokens=0)
        self.cost = Cost(usd=0, provenance='no provider calls')
        self._held: list[tuple[Usage | None, float | None, bool]] = []
        self._in_flight = False  # a call was admitted and no usage has come back for it

    @property
    def remaining_seconds(self) -> float:
        """Return remaining wall time, including retries and tools; inf without a limit."""
        if self.budget.max_seconds is None:
            return math.inf
        return max(0, self.budget.max_seconds - (time.monotonic() - self.started))

    def cut_at_output_limit(self, stop: object) -> bool:
        return self.budget.stop_on_output_limit and stop in (
            'max_tokens',
            'model_context_window_exceeded',
            'max_output_tokens',
        )

    @property
    def request_timeout(self) -> float | None:
        """Deadline for one provider call or action; None without a wall-clock limit."""
        return None if self.budget.max_seconds is None else self.remaining_seconds

    @property
    def reason(self) -> TerminationReason | None:
        """Return an exhausted time or spend bound, without checking turn admission."""
        if self.remaining_seconds <= 0:
            return 'time_budget'
        limit = self.budget.max_cost_usd
        if limit is not None and (self.cost.usd is None or self.cost.usd >= limit):
            return 'cost_budget'
        return None

    def check(self) -> None:
        """Raise BudgetExceeded when time or spend disallows further work."""
        if reason := self.reason:
            raise BudgetExceeded(reason)

    def before_turn(self) -> None:
        """Admit one provider call, raising BudgetExceeded at an exhausted bound."""
        self.check()
        if self.budget.max_turns is not None and self.turns >= self.budget.max_turns:
            raise BudgetExceeded('turn_budget')
        self.turns += 1
        self._in_flight = True

    def add_usage(self, usage: Usage | None, cost: Cost, *, complete: bool = True) -> None:
        """Accumulate a response's usage and cost, propagating unknown costs, and hold them
        for the trace (see :meth:`take_unrecorded`).

        Args:
            usage: Disjoint token usage; None when the response reported none.
            cost: Its cost, with provenance.
            complete: False when *usage* is only part of what the response used.
        """
        self._in_flight = False
        if usage is not None:
            self.usage = self.usage + usage
        total = None if self.cost.usd is None or cost.usd is None else self.cost.usd + cost.usd
        sources = list(dict.fromkeys((self.cost.provenance, cost.provenance)))
        self.cost = Cost(
            usd=total,
            provenance='; '.join(source for source in sources if source != 'no provider calls'),
        )
        self.hold(usage, cost.usd, complete=complete)

    def hold(self, usage: Usage | None, cost_usd: float | None, *, complete: bool = True) -> None:
        """Hold usage for the next trace step or the trace's unattached usage, without
        counting it again here (a CLI run's, which its events already counted).

        Args:
            usage: Token usage; None when it is unknown.
            cost_usd: Its USD cost; None when unknown.
            complete: False when *usage* is only part of what was used.
        """
        self._held.append((usage, cost_usd, complete and usage is not None))

    def take_unrecorded(self) -> tuple[Usage | None, float | None, bool]:
        """Return and release what is held: the usage reported (None without any), its USD
        (None when any of it has no cost) and whether every call reported all its usage."""
        held, self._held = self._held, []
        usage, cost_usd = sum_usage((tokens, usd) for tokens, usd, _ in held)
        return usage, cost_usd, all(done for *_, done in held)

    def record_unattached(
        self, session: Session | TracedSession, messages: Sequence[TraceMessage] = ()
    ) -> None:
        """Record what is held as *session*'s unattached usage, if it is a TracedSession,
        and mark the trace's usage incomplete if any of it is, or if a call is still in
        flight (an exception escaped before its usage came back). The models named so far
        (``served_models``) are recorded with it.

        Idempotent, since what it records is released, so :meth:`result` and an agent's
        ``finally`` can both call it. A trace already closed is left as it is (logged), so
        an error that ended the run is never masked by this.

        Args:
            session: The episode's session.
            messages: Model messages no step took, recorded as the trace's unattached
                messages; pass them once, when the run ends.
        """
        if not isinstance(session, TracedSession):
            return
        if self._in_flight:
            self._in_flight = False
            self.hold(None, None, complete=False)
        usage, cost_usd, complete = self.take_unrecorded()
        try:
            if messages:
                session.record_unattached_messages(messages)
            if usage is not None:
                session.record_unattached_usage(usage, cost_usd)
            if not complete:
                session.mark_usage_incomplete()
            if named := tuple(dict.fromkeys(filter(None, self.served_models))):
                session.record_served_models(named)
        except SessionClosedError:
            logger.warning(
                'Trace %s closed before its last messages and usage were recorded',
                session.trace_id,
            )

    def failure(self, exc: BaseException) -> TerminationReason:
        """Why an episode that *exc* ended stopped: ``time_budget`` once the clock ran out,
        ``provider_error`` if :func:`provider_failed`, else ``error``."""
        if self.remaining_seconds <= 0:
            return 'time_budget'
        return 'provider_error' if provider_failed(exc) else 'error'

    def result(
        self,
        session: Session,
        reason: TerminationReason,
        final_text: str = '',
        error: str | None = None,
        plain_reply: str | None = None,
    ) -> AgentResult:
        """Snapshot accounting and the session's real actions without grading.

        A reason that is nothing the policy did (``provider_error``, ``setup_error``,
        ``model_mismatch``) also abandons the session, so whoever scores it gets no verdict,
        not a 0. Under a TracedSession, usage no step took is recorded first (see
        :meth:`record_unattached`), so the trace's totals are the episode's. A *final_text*
        goes to the session as the agent's reply, for the final verifier to read (see
        :meth:`Session.reply`); with a *plain_reply* (the same reply, less redacted), the
        verifier reads that and records keep *final_text*. The trajectory is a copy redacted
        as a trace's observations are (see :func:`~deepgym.traces.redacted.redact_trajectory`).
        """
        self.record_unattached(session)
        if final_text:
            session.reply(final_text if plain_reply is None else plain_reply, recorded=final_text)
        if reason in ('provider_error', 'setup_error', 'model_mismatch'):
            session.abandon(reason, error or reason)
        elif reason in CUT_SHORT:
            session.cut_short()
        return AgentResult(
            trajectory=redact_trajectory(session.trajectory)[0],
            usage=self.usage,
            cost=self.cost,
            termination_reason=reason,
            turns=self.turns,
            served_models=tuple(self.served_models),
            elapsed_seconds=time.monotonic() - self.started,
            final_text=final_text,
            error=error,
            replied=bool(final_text),
        )


def apply_action(
    session: Session | TracedSession,
    action: Action,
    tracker: BudgetTracker,
    messages: Sequence[TraceMessage] = (),
) -> StepResult:
    """Apply *action* within the remaining time. An agent says itself when it is done, so no
    line that a command prints ends the episode. The session is told so only for a shell action,
    as somebody's own stand-in for one may not know the option.

    Under a TracedSession the step also records *messages* and the usage and cost of the
    responses since the last step (see :meth:`BudgetTracker.take_unrecorded`): the first
    action of a reply carries the reply's usage, later ones none. Usage that includes a
    response without usage goes outside any step instead, and usage a refused step didn't
    record stays held.
    """
    how: dict[str, Any] = {'timeout': tracker.request_timeout}
    if action.action_type in get_args(ShellActionType):
        how['only_done_ends'] = True
    if not isinstance(session, TracedSession):
        return session.step(action, **how)
    usage, cost_usd, complete = tracker.take_unrecorded()
    if not complete:
        # A response that reported no usage can't be priced on a step: record it outside.
        tracker.hold(usage, cost_usd, complete=False)
        tracker.record_unattached(session)
        usage = cost_usd = None
    recorded = session.step_count
    try:
        return session.step(action, messages, usage=usage, cost_usd=cost_usd, **how)
    except BaseException:
        if usage is not None and session.step_count == recorded:
            tracker.hold(usage, cost_usd)  # refused before recording: hold it for later
        raise
