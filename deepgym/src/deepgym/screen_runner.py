"""Run one screen attempt with a shipped harness and keep its trace."""

from __future__ import annotations

import re
import threading
from collections.abc import Callable
from functools import cache, partial

from deepgym.agents import (
    AnthropicComputerAgent,
    AnthropicToolAgent,
    Budget,
    ClaudeCodeAgent,
    CodexAgent,
    OpenAIComputerAgent,
    OpenAIToolAgent,
    TokenPrices,
)
from deepgym.agents.base import play_episode
from deepgym.agents.completion import anthropic_reply, openai_reply
from deepgym.agents.providers import AnthropicEffort, OpenAIMaximum
from deepgym.claude_code_reply import MOST_OUTPUT_TOKENS, SYSTEM_PROMPT, OwnClaudeCode
from deepgym.console.job_agents import AGENTS, session_agent, single_reply
from deepgym.console.schemas import AgentKind
from deepgym.core import DeepGym
from deepgym.factory.builder_credentials import host_credential
from deepgym.models import Environment
from deepgym.screen import ScreenAttempt, Task, observed_models
from deepgym.screen_effort import NoEffortLevelsError, anthropic_limits
from deepgym.screen_failure import ungraded, without_steps
from deepgym.screen_ready import host_login, own_claude_code
from deepgym.traces import AgentMeta, write_trace
from deepgym.traces.completion import grade_and_trace, single_turn_prompt
from deepgym.who_waits import when_free

# A name that a reply repeats as it is, such as claude-opus-5-6. What an alias stands for, or a name
# with more to it such as [1m], is not known here.
_FULL_NAME = re.compile(r'claude-[a-z]+-\d{1,2}(-\d{1,2})?')
# What the trace records as that output limit.
_LOGIN_MAXIMUM = (
    f"Claude Code's upper limit for the model (asked for {MOST_OUTPUT_TOKENS}, which Claude "
    'Code clamps to it)'
)


def _anthropic_maximum(
    model: str, host_relay: bool = False
) -> tuple[str, AnthropicEffort, int] | None:
    """The own name of *model*, its highest effort and its most output, or None (see
    :func:`anthropic_limits`)."""
    if (found := anthropic_limits(model, host_relay)) is None:
        return None
    name, (highest, *_), tokens = found
    return name, highest, tokens


def make_runner(
    dg: DeepGym,
    agent_kind: AgentKind,
    *,
    allow_model_credentials: bool = False,
    host_relay: bool = False,
    prices: TokenPrices | None = None,
    effort: AnthropicEffort | None = None,
) -> Callable[[Task, str, int], ScreenAttempt]:
    """Build the runner of a screen's attempts. Capability discovery is scoped to this screen.

    Args:
        dg: The client that grades and traces each attempt.
        agent_kind: The harness that drives the model.
        allow_model_credentials: Let a CLI agent's commands read the provider key.
        host_relay: Keep a CLI agent's model credential on the host, which forwards its calls.
            Claude Code's model maximum is then asked with the host's key. A host with only a
            login is not asked: Claude Code runs at its upper limit for the model, as the
            trace records. A run whose host credential has no per-token price records why
            its cost is unknown, in its trace and on its attempt.
        prices: The model's list prices. The harness costs its replies with them, and an
            attempt's cost is the one its trace records.
        effort: The level to ask for in place of the model's highest. Codex takes none.

    Returns:
        A function that runs one attempt of a task with a model and returns what it recorded. A
        single answer of Claude Code comes from the host's own (:class:`OwnClaudeCode`). If
        *effort* names a level and a model of OpenAI's has none, it raises NoEffortLevelsError.
    """
    look_up = partial(_anthropic_maximum, host_relay=True) if host_relay else _anthropic_maximum
    anthropic_maximum, claude_program = cache(look_up), cache(own_claude_code)
    looking_up = threading.Lock()
    openai_maxima: dict[str, OpenAIMaximum] = {}
    provider = AGENTS[agent_kind].provider
    budget = Budget(max_turns=None, max_seconds=None, stop_on_output_limit=True)

    def found_claude() -> str:
        with looking_up:
            return claude_program()

    def run_attempt(env: Task, model: str, attempt: int) -> ScreenAttempt:
        if agent_kind == 'claude-code' and single_reply(env, agent_kind):
            return _own_answer(dg, env, model, attempt, found_claude, prices, effort or 'max')
        maximum = openai_maxima.setdefault(model, OpenAIMaximum(only=effort))
        asked = effort or (None if maximum.no_levels else 'maximum')
        sampling = {'effort': asked, 'attempt': attempt}
        meta = AgentMeta(name=agent_kind, model=model, sampling=sampling)
        traced = None
        resolved_model = None
        selected_effort = None
        unknown_cost = None
        try:
            if host_relay:  # a host login has no per-token price: its relay says why
                unknown_cost = host_login(provider).billing
            if unknown_cost:
                meta = _sampled(meta, cost=f'unknown: {unknown_cost}')
            if provider == 'anthropic':
                with looking_up:  # attempts that start together share one lookup
                    found = anthropic_maximum(model)
                if found is None:  # the host login
                    meta = _sampled(meta, max_tokens=_LOGIN_MAXIMUM)
                else:
                    resolved_model, highest, tokens = found
                    level = selected_effort = effort or highest
                    meta = _sampled(meta, effort=level, max_tokens=tokens)
            if single_reply(env, agent_kind):
                provenance = dg.provenance(env, meta)
                prompt = single_turn_prompt(env)
                answer = (
                    anthropic_reply(model, prompt, effort=level, max_tokens=tokens)
                    if provider == 'anthropic'
                    else openai_reply(model, prompt, effort=maximum)
                )
                if maximum.selected or maximum.no_levels:
                    meta = _sampled(meta, effort=maximum.selected)
                    provenance = provenance.model_copy(update={'agent': meta})
                trace, grade = grade_and_trace(
                    dg, env, provenance, answer, provider, prices, prompt=prompt
                )
                served = observed_models(agent_kind, response=answer.response)
                reason, error, trace_id = answer.termination, answer.error, trace.trace_id
            else:
                harness = session_agent(
                    agent_kind,
                    model,
                    allow_model_credentials=allow_model_credentials,
                    host_relay=host_relay,
                    prices=prices,
                )
                if isinstance(harness, ClaudeCodeAgent):
                    looked_up = (
                        {'anthropic_effort': level, 'anthropic_output_tokens': tokens}
                        if found
                        else {
                            'anthropic_effort': effort or 'max',
                            'anthropic_output_tokens': MOST_OUTPUT_TOKENS,
                        }
                    )
                    harness = harness.model_copy(update={'maximum_effort': True, **looked_up})
                elif isinstance(harness, CodexAgent):
                    harness = harness.model_copy(update={'maximum_effort': True})
                elif isinstance(harness, (AnthropicToolAgent, AnthropicComputerAgent)):
                    harness.effort, harness.max_tokens = level, tokens
                elif isinstance(harness, (OpenAIToolAgent, OpenAIComputerAgent)):
                    harness.effort = maximum
                traced = when_free(dg.trace, env, meta)
                with traced:
                    result, grade = play_episode(traced, harness, task=env.task, budget=budget)
                if isinstance(harness, CodexAgent) and (
                    last := result.trajectory.final_observation
                ):
                    selected_effort = (last.metadata or {}).get('reasoning_effort')
                served = result.served_models or observed_models(
                    agent_kind, messages=result.messages, trace=traced.trace
                )
                reason, error, trace_id = result.termination_reason, result.error, traced.trace_id
        except Exception as exc:
            if traced is None or not traced.path.is_file():
                return without_steps(dg, env, meta, exc, unknown_cost)
            grade = ungraded(exc)
            return ScreenAttempt.from_result(
                grade,
                traced.trace_id,
                termination_reason=grade.error_type,
                cost_usd=traced.trace.cost_usd,
                unknown_cost_reason=unknown_cost,
            )
        if effort and maximum.no_levels:
            raise NoEffortLevelsError(model)
        if traced is None:
            write_trace(trace)
        else:
            trace = traced.trace
        return ScreenAttempt.from_result(
            grade,
            trace_id,
            termination_reason=reason,
            error=error,
            served_models=served,
            requested_model=model,
            resolved_model=resolved_model,
            effort=selected_effort or effort or maximum.selected,
            cost_usd=trace.cost_usd,
            unknown_cost_reason=unknown_cost,
        )

    return run_attempt


def _own_answer(
    dg: DeepGym,
    env: Environment,
    model: str,
    attempt: int,
    found_claude: Callable[[], str],
    prices: TokenPrices | None,
    effort: AnthropicEffort,
) -> ScreenAttempt:
    """One attempt at *env* by the host's own Claude Code, whose program *found_claude* gives. The
    login is read for each one anew, since the host's Claude Code renews it."""
    asked = {'attempt': attempt, 'max_tokens': _LOGIN_MAXIMUM, 'system_prompt': SYSTEM_PROMPT}
    meta = AgentMeta(name='claude-code', model=model, sampling={'effort': effort, **asked})
    unknown_cost = None
    try:
        claude = OwnClaudeCode(found_claude(), host_credential('claude'))
        if unknown_cost := claude.unknown_cost:
            meta = _sampled(meta, cost=f'unknown: {unknown_cost}')
        provenance = dg.provenance(env, meta)
        answer, prompt, version = claude.answer(model, single_turn_prompt(env), effort)
        served = observed_models('claude-code', response=answer.response)
        update = {'version': version, 'served_models': tuple(filter(None, served))}
        provenance = provenance.model_copy(update={'agent': meta.model_copy(update=update)})
        trace, grade = grade_and_trace(
            dg, env, provenance, answer, 'anthropic', prices, prompt=prompt
        )
    except Exception as exc:
        return without_steps(dg, env, meta, exc, unknown_cost)
    write_trace(trace)
    return ScreenAttempt.from_result(
        grade,
        trace.trace_id,
        termination_reason=answer.termination,
        error=answer.error,
        served_models=served,
        requested_model=model,
        resolved_model=model if _FULL_NAME.fullmatch(model) else None,
        effort=effort,
        cost_usd=trace.cost_usd,
        unknown_cost_reason=unknown_cost,
    )


def _sampled(meta: AgentMeta, **sampling: str | int | None) -> AgentMeta:
    """*meta*, which says this of its sampling too."""
    return meta.model_copy(update={'sampling': {**meta.sampling, **sampling}})
