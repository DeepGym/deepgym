"""Run one screen attempt with a shipped harness and keep its trace."""

from __future__ import annotations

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
from deepgym.console.job_agents import AGENTS, session_agent, single_reply, works_from_here
from deepgym.console.schemas import AgentKind
from deepgym.core import DeepGym
from deepgym.own_claude_code import MOST_OUTPUT_TOKENS
from deepgym.screen import ScreenAttempt, Task, observed_models
from deepgym.screen_effort import NoEffortLevelsError, anthropic_limits
from deepgym.screen_failure import ended_by
from deepgym.screen_own_claude import LOGIN_MAXIMUM, own_attempt, sampled
from deepgym.screen_ready import host_login, own_claude_code
from deepgym.traces import AgentMeta, write_trace
from deepgym.traces.completion import grade_and_trace, single_turn_prompt
from deepgym.who_waits import when_free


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
        A function that runs one attempt of a task with a model and returns what it recorded.
        Claude Code is the host's own where it works from here (see :func:`works_from_here`). If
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
        if works_from_here(env, agent_kind, inside=allow_model_credentials or host_relay):
            how = {'effort': effort or 'max', 'prices': prices, 'budget': budget}
            return own_attempt(dg, env, model, attempt, found_claude, **how)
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
                meta = sampled(meta, cost=f'unknown: {unknown_cost}')
            if provider == 'anthropic':
                with looking_up:  # attempts that start together share one lookup
                    found = anthropic_maximum(model)
                if found is None:  # the host login
                    meta = sampled(meta, max_tokens=LOGIN_MAXIMUM)
                else:
                    resolved_model, highest, tokens = found
                    level = selected_effort = effort or highest
                    meta = sampled(meta, effort=level, max_tokens=tokens)
            if single_reply(env, agent_kind):
                provenance = dg.provenance(env, meta)
                prompt = single_turn_prompt(env)
                answer = (
                    anthropic_reply(model, prompt, effort=level, max_tokens=tokens)
                    if provider == 'anthropic'
                    else openai_reply(model, prompt, effort=maximum)
                )
                if maximum.selected or maximum.no_levels:
                    meta = sampled(meta, effort=maximum.selected)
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
            return ended_by(exc, dg, env, meta, traced, unknown_cost)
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
