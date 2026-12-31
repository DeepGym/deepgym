"""Run one screen attempt with a shipped harness and keep its trace."""

from __future__ import annotations

import threading
from collections.abc import Callable
from datetime import datetime, timezone
from functools import cache, partial
from typing import TYPE_CHECKING, cast
from uuid import uuid4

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
from deepgym.agents.base import play_episode, provider_failed
from deepgym.agents.completion import anthropic_reply, openai_reply
from deepgym.agents.providers import (
    SDK_RETRIES,
    AnthropicEffort,
    OpenAIMaximum,
    anthropic_client,
    api_error,
    signs_requests,
)
from deepgym.cli_codex_login import codex_login
from deepgym.cli_host_login import claude_login, trusted_context
from deepgym.console.job_agents import (
    AGENTS,
    missing_key,
    missing_sdk,
    session_agent,
    single_reply,
)
from deepgym.console.schemas import CLI_AGENTS, AgentKind, ModelProvider
from deepgym.core import DeepGym
from deepgym.sandbox import error_result
from deepgym.screen import ScreenAttempt, Task, observed_models
from deepgym.traces import AgentMeta, Trace, write_trace
from deepgym.traces.completion import grade_and_trace, single_turn_prompt
from deepgym.who_waits import when_free

if TYPE_CHECKING:
    from anthropic import Anthropic

    from deepgym.cli_host_login import HostRelay

# Claude Code's output limit where DeepGym sends no model lookup of its own, as on a host login:
# request the most. It is above every model's upper limit (128000 at most in Claude Code
# 2.1.337's table), and Claude Code clamps it to the model's own ("Capped from X to Y").
MOST_OUTPUT_TOKENS = 1_000_000
# What the trace records as that output limit.
_LOGIN_MAXIMUM = (
    f"Claude Code's upper limit for the model (asked for {MOST_OUTPUT_TOKENS}, which Claude "
    'Code clamps to it)'
)


def _host_login(provider: ModelProvider) -> HostRelay:
    """What the host's own CLI of *provider* calls its model with.

    Raises:
        ValueError: If the host has none, or the relay can't carry it.
    """
    return (claude_login if provider == 'anthropic' else codex_login)()


def other_agent(agent_kind: AgentKind) -> AgentKind:
    """The agent that does with the other provider's models what *agent_kind* does with its own."""
    spec, cli = AGENTS[agent_kind], agent_kind in CLI_AGENTS
    return next(
        kind
        for kind, other in AGENTS.items()
        if other.provider != spec.provider
        and other.env_kind == spec.env_kind
        and (kind in CLI_AGENTS) == cli
    )


def lacking(agent_kind: AgentKind, *, host_relay: bool) -> tuple[str | None, str | None]:
    """What *agent_kind* lacks on this host to call its model, each with what to do or None: the
    SDK, without which no attempt can run, and the key or the host's login. That one may come from
    a place not known here, so its lack is no proof. No request is sent."""
    provider = AGENTS[agent_kind].provider
    # Codex needs no SDK here. Claude Code does: its model is looked up with it, but on a login.
    needs_sdk, credential = agent_kind != 'codex', None
    if host_relay:
        try:
            login = _host_login(provider)
            needs_sdk = needs_sdk and not login.billing
        except ValueError as exc:
            needs_sdk, credential = False, str(exc)  # the login still to come may need none
    else:
        credential = missing_key(provider)
    sdk = missing_sdk(provider) if needs_sdk else None
    if credential and not sdk and agent_kind not in CLI_AGENTS and signs_requests(provider):
        credential = None
    return sdk, credential


def _anthropic_maximum(
    model: str, host_relay: bool = False
) -> tuple[str, AnthropicEffort, int] | None:
    """Anthropic requires max_tokens even when the caller sets no output limit. With
    *host_relay*, ask with the key the host's Claude Code calls the model API with
    (:func:`_as_host_claude_code`). None for a host with only a login: it carries Claude
    Code's own calls, never one of DeepGym's."""
    if host_relay:
        relay = _host_login('anthropic')
        if relay.billing:
            return None
        asking = _as_host_claude_code(relay)
    else:
        asking = anthropic_client(max_retries=SDK_RETRIES)
    from anthropic import APIError

    with asking as client:
        try:
            info = client.models.retrieve(model)
        except APIError as exc:
            raise ValueError(f'Anthropic {api_error(exc)}') from exc
    efforts = info.capabilities.effort if info.capabilities else None
    if info.max_tokens and efforts and efforts.supported:
        for level in ('max', 'xhigh', 'high', 'medium', 'low'):
            if getattr(getattr(efforts, level, None), 'supported', False):
                return info.id, cast(AnthropicEffort, level), info.max_tokens
    raise ValueError(f'{model}: Anthropic did not declare a maximum output and effort level')


def _as_host_claude_code(relay: HostRelay) -> Anthropic:
    """An Anthropic client that calls the model API with the key the host's Claude Code calls it
    with, through its endpoint and network path (*relay*, from
    :func:`~deepgym.cli_host_login.claude_login`). Only a key names a workspace, as in the
    relay."""
    from anthropic import DefaultHttpxClient

    signed = {name: value.removeprefix('Bearer ') for name, value in relay.headers.items()}
    path = {'proxy': relay.proxy, 'verify': trusted_context(relay.trust), 'trust_env': False}
    options = {
        'base_url': relay.upstream,
        'api_key': signed.get('x-api-key'),
        'auth_token': signed.get('authorization'),
        'http_client': DefaultHttpxClient(**path),
        'max_retries': SDK_RETRIES,
    }
    return anthropic_client(**options)


def make_runner(
    dg: DeepGym,
    agent_kind: AgentKind,
    *,
    allow_model_credentials: bool = False,
    host_relay: bool = False,
    prices: TokenPrices | None = None,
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

    Returns:
        A function that runs one attempt of a task with a model and returns what it recorded.
    """
    look_up = partial(_anthropic_maximum, host_relay=True) if host_relay else _anthropic_maximum
    anthropic_maximum = cache(look_up)
    looking_up = threading.Lock()
    openai_maxima: dict[str, OpenAIMaximum] = {}
    provider = AGENTS[agent_kind].provider
    budget = Budget(max_turns=None, max_seconds=None, stop_on_output_limit=True)

    def run_attempt(env: Task, model: str, attempt: int) -> ScreenAttempt:
        meta = AgentMeta(
            name=agent_kind, model=model, sampling={'effort': 'maximum', 'attempt': attempt}
        )
        traced = None
        resolved_model = None
        selected_effort = None
        unknown_cost = None
        try:
            if host_relay:  # a host login has no per-token price: its relay says why
                unknown_cost = _host_login(provider).billing
            if unknown_cost:
                update = {'sampling': {**meta.sampling, 'cost': f'unknown: {unknown_cost}'}}
                meta = meta.model_copy(update=update)
            effort = openai_maxima.setdefault(model, OpenAIMaximum())
            if provider == 'anthropic':
                with looking_up:  # attempts that start together share one lookup
                    found = anthropic_maximum(model)
                if found is None:  # the host login
                    sampling = {**meta.sampling, 'max_tokens': _LOGIN_MAXIMUM}
                else:
                    resolved_model, level, tokens = found
                    selected_effort = level
                    sampling = {**meta.sampling, 'effort': level, 'max_tokens': tokens}
                meta = meta.model_copy(update={'sampling': sampling})
            if single_reply(env, agent_kind):
                provenance = dg.provenance(env, meta)
                prompt = single_turn_prompt(env)
                answer = (
                    anthropic_reply(model, prompt, effort=level, max_tokens=tokens)
                    if provider == 'anthropic'
                    else openai_reply(model, prompt, effort=effort)
                )
                if effort.selected:
                    meta = meta.model_copy(
                        update={'sampling': {**meta.sampling, 'effort': effort.selected}}
                    )
                    provenance = provenance.model_copy(update={'agent': meta})
                trace, grade = grade_and_trace(
                    dg, env, provenance, answer, provider, prices, prompt=prompt
                )
                served = observed_models(agent_kind, response=answer.response)
                reason, trace_id = answer.termination, trace.trace_id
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
                        else {'anthropic_output_tokens': MOST_OUTPUT_TOKENS}
                    )
                    harness = harness.model_copy(update={'maximum_effort': True, **looked_up})
                elif isinstance(harness, CodexAgent):
                    harness = harness.model_copy(update={'maximum_effort': True})
                elif isinstance(harness, (AnthropicToolAgent, AnthropicComputerAgent)):
                    harness.effort, harness.max_tokens = level, tokens
                elif isinstance(harness, (OpenAIToolAgent, OpenAIComputerAgent)):
                    harness.effort = effort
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
                reason, trace_id = result.termination_reason, traced.trace_id
        except Exception as exc:
            grade = error_result(exc)
            reason = (
                'provider_error'
                if provider_failed(exc)
                else 'setup_error'
                if isinstance(exc, (ImportError, ValueError))
                else grade.error_type or 'setup_error'
            )
            grade = grade.model_copy(update={'error_type': reason})
            if traced is not None and traced.path.is_file():
                return ScreenAttempt.from_result(
                    grade,
                    traced.trace_id,
                    termination_reason=reason,
                    cost_usd=traced.trace.cost_usd,
                    unknown_cost_reason=unknown_cost,
                )
            trace = Trace(
                trace_id=uuid4().hex,
                task=env.task,
                provenance=dg.provenance(env, meta),
                result=grade,
                error=grade.output,
                finished_at=datetime.now(timezone.utc),
            )
            write_trace(trace)
            return ScreenAttempt.from_result(
                grade, trace.trace_id, termination_reason=reason, unknown_cost_reason=unknown_cost
            )
        if traced is None:
            write_trace(trace)
        else:
            trace = traced.trace
        return ScreenAttempt.from_result(
            grade,
            trace_id,
            termination_reason=reason,
            served_models=served,
            requested_model=model,
            resolved_model=resolved_model,
            effort=selected_effort or effort.selected,
            cost_usd=trace.cost_usd,
            unknown_cost_reason=unknown_cost,
        )

    return run_attempt
