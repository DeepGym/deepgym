"""Run one screen attempt with a shipped harness and keep its trace."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
from functools import cache
from typing import cast
from uuid import uuid4

from deepgym.agents import (
    AnthropicComputerAgent,
    AnthropicToolAgent,
    Budget,
    ClaudeCodeAgent,
    CodexAgent,
    OpenAIComputerAgent,
    OpenAIToolAgent,
)
from deepgym.agents.base import play_episode, provider_failed
from deepgym.agents.completion import anthropic_reply, openai_reply
from deepgym.agents.providers import SDK_RETRIES, AnthropicEffort, OpenAIMaximum, anthropic_client
from deepgym.console.job_agents import AGENTS, session_agent
from deepgym.console.schemas import AgentKind
from deepgym.core import DeepGym
from deepgym.integrations.verl import extract_code
from deepgym.models import Environment
from deepgym.sandbox import error_result
from deepgym.screen import ScreenAttempt, Task, observed_models
from deepgym.traces import AgentMeta, Trace, write_trace
from deepgym.traces.completion import grade_reply, reply_trace


def _anthropic_maximum(model: str) -> tuple[str, AnthropicEffort, int]:
    """Anthropic requires max_tokens even when the caller sets no output limit."""
    with anthropic_client(max_retries=SDK_RETRIES) as client:
        info = client.models.retrieve(model)
    efforts = info.capabilities.effort if info.capabilities else None
    if info.max_tokens and efforts and efforts.supported:
        for level in ('max', 'xhigh', 'high', 'medium', 'low'):
            if getattr(getattr(efforts, level, None), 'supported', False):
                return info.id, cast(AnthropicEffort, level), info.max_tokens
    raise ValueError(f'{model}: Anthropic did not declare a maximum output and effort level')


def make_runner(
    dg: DeepGym, agent_kind: AgentKind, *, allow_model_credentials: bool = False
) -> Callable[[Task, str, int], ScreenAttempt]:
    """Build a sequential screen runner. Capability discovery is scoped to this screen."""
    anthropic_maximum = cache(_anthropic_maximum)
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
        try:
            effort = openai_maxima.setdefault(model, OpenAIMaximum())
            if provider == 'anthropic':
                resolved_model, level, tokens = anthropic_maximum(model)
                selected_effort = level
                meta = meta.model_copy(
                    update={'sampling': {**meta.sampling, 'effort': level, 'max_tokens': tokens}}
                )
            if isinstance(env, Environment):
                provenance = dg.provenance(env, meta)
                answer = (
                    anthropic_reply(model, env.task, effort=level, max_tokens=tokens)
                    if provider == 'anthropic'
                    else openai_reply(model, env.task, effort=effort)
                )
                if effort.selected:
                    meta = meta.model_copy(
                        update={'sampling': {**meta.sampling, 'effort': effort.selected}}
                    )
                    provenance = provenance.model_copy(update={'agent': meta})
                solution = extract_code(answer.text) if answer.termination == 'completed' else ''
                grade = grade_reply(dg, env, answer, solution)
                trace = reply_trace(env, provenance, answer, solution, grade, provider)
                served = observed_models(agent_kind, response=answer.response)
                reason, trace_id = answer.termination, trace.trace_id
            else:
                harness = session_agent(
                    agent_kind, model, allow_model_credentials=allow_model_credentials
                )
                if isinstance(harness, ClaudeCodeAgent):
                    harness = harness.model_copy(
                        update={
                            'maximum_effort': True,
                            'anthropic_effort': level,
                            'anthropic_output_tokens': tokens,
                        }
                    )
                elif isinstance(harness, CodexAgent):
                    harness = harness.model_copy(update={'maximum_effort': True})
                elif isinstance(harness, (AnthropicToolAgent, AnthropicComputerAgent)):
                    harness.effort, harness.max_tokens = level, tokens
                elif isinstance(harness, (OpenAIToolAgent, OpenAIComputerAgent)):
                    harness.effort = effort
                traced = dg.trace(env, meta)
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
                return ScreenAttempt.from_result(grade, traced.trace_id, termination_reason=reason)
            trace = Trace(
                trace_id=uuid4().hex,
                task=env.task,
                provenance=dg.provenance(env, meta),
                result=grade,
                error=grade.output,
                finished_at=datetime.now(timezone.utc),
            )
            write_trace(trace)
            return ScreenAttempt.from_result(grade, trace.trace_id, termination_reason=reason)
        if traced is None:
            write_trace(trace)
        return ScreenAttempt.from_result(
            grade,
            trace_id,
            termination_reason=reason,
            served_models=served,
            requested_model=model,
            resolved_model=resolved_model,
            effort=selected_effort or effort.selected,
        )

    return run_attempt
