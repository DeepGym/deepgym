"""A screen's attempt by the Claude Code of this machine: it gives a gym its one answer, or works in
its session with DeepGym's tools. The login never gets near a sandbox."""

from __future__ import annotations

import re
from collections.abc import Callable

from deepgym import claude_code_reply, claude_code_session
from deepgym.agents.base import Budget, TokenPrices, play_episode
from deepgym.agents.providers import AnthropicEffort
from deepgym.claude_code_session import ClaudeCodeOutside
from deepgym.core import DeepGym
from deepgym.factory.builder_credentials import host_credential
from deepgym.models import Environment, MultiTurnEnvironment
from deepgym.own_claude_code import MOST_OUTPUT_TOKENS, OwnClaudeCode
from deepgym.screen import ScreenAttempt, observed_models
from deepgym.screen_failure import ended_by
from deepgym.traces import AgentMeta, write_trace
from deepgym.traces.completion import grade_and_trace, single_turn_prompt
from deepgym.who_waits import when_free

LOGIN_MAXIMUM = (
    f"Claude Code's upper limit for the model (asked for {MOST_OUTPUT_TOKENS}, which Claude "
    'Code clamps to it)'
)
"""What a trace records as the output limit of a Claude Code whose model was not looked up."""
# A name that a reply repeats as it is, such as claude-opus-5-6. What an alias stands for, or a name
# with more to it such as [1m], is not known here.
_FULL_NAME = re.compile(r'claude-[a-z]+-\d{1,2}(-\d{1,2})?')


def own_attempt(
    dg: DeepGym,
    env: Environment | MultiTurnEnvironment,
    model: str,
    attempt: int,
    found_claude: Callable[[], str],
    *,
    effort: AnthropicEffort,
    prices: TokenPrices | None,
    budget: Budget,
) -> ScreenAttempt:
    """One attempt at *env* by the host's own Claude Code, whose program *found_claude* gives. The
    login is read for each one anew, since the host's Claude Code renews it."""
    way = claude_code_reply if isinstance(env, Environment) else claude_code_session
    asked = {'attempt': attempt, 'max_tokens': LOGIN_MAXIMUM, 'system_prompt': way.SYSTEM_PROMPT}
    meta = AgentMeta(name=way.NAME, model=model, sampling={'effort': effort, **asked})
    unknown_cost = traced = None
    try:
        claude = OwnClaudeCode(found_claude(), host_credential('claude'))
        if unknown_cost := claude.unknown_cost:
            meta = sampled(meta, cost=f'unknown: {unknown_cost}')
        if isinstance(env, Environment):
            provenance = dg.provenance(env, meta)
            answered = claude_code_reply.ask(claude, model, single_turn_prompt(env), effort)
            answer, prompt, version = answered
            served = observed_models(way.NAME, response=answer.response)
            update = {'version': version, 'served_models': tuple(filter(None, served))}
            provenance = provenance.model_copy(update={'agent': meta.model_copy(update=update)})
            trace, grade = grade_and_trace(
                dg, env, provenance, answer, 'anthropic', prices, prompt=prompt
            )
            reason, error = answer.termination, trace.error
        else:
            agent = ClaudeCodeOutside(claude, model, prices, effort)
            traced = when_free(dg.trace, env, meta)
            with traced:
                result, grade = play_episode(traced, agent, task=env.task, budget=budget)
            trace, served = traced.trace, result.served_models
            reason, error = result.termination_reason, result.error
    except Exception as exc:
        return ended_by(exc, dg, env, meta, traced, unknown_cost)
    if traced is None:
        write_trace(trace)
    return ScreenAttempt.from_result(
        grade,
        trace.trace_id,
        recorded=trace.result,
        termination_reason=reason,
        error=error,
        served_models=served,
        requested_model=model,
        resolved_model=model if _FULL_NAME.fullmatch(model) else None,
        effort=effort,
        cost_usd=trace.cost_usd,
        unknown_cost_reason=unknown_cost,
    )


def sampled(meta: AgentMeta, **sampling: str | int | None) -> AgentMeta:
    """*meta*, which says this of its sampling too."""
    return meta.model_copy(update={'sampling': {**meta.sampling, **sampling}})
