"""Run job episodes on a background thread pool, each recorded as a trace.

A session environment's episode runs its agent harness through ``dg.trace``. A single-turn
attempt asks the model for one reply, grades the solution in it, and writes the same kind
of trace: the task as the user message, the full provider response as the assistant's,
the solution as the action, and the grade.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from uuid import uuid4

from deepgym.agents.base import Budget, TerminationReason, play_episode
from deepgym.agents.completion import Reply, unanswered_result
from deepgym.agents.providers import response_usage, stream_cut
from deepgym.console.job_agents import AGENTS, build_agent, reply
from deepgym.console.job_store import EpisodeKey, JobStore
from deepgym.console.runner import elapsed_ms
from deepgym.console.schemas import JobCreate, JobSummary
from deepgym.core import DeepGym
from deepgym.exceptions import error_type_for
from deepgym.integrations.verl import extract_code
from deepgym.models import Action, Environment, MultiTurnEnvironment, Observation, RunResult
from deepgym.sandbox import error_result
from deepgym.traces import (
    AgentMeta,
    Provenance,
    Trace,
    TraceMessage,
    TraceStep,
    Usage,
    write_trace,
)
from deepgym.traces.schema import json_text

logger = logging.getLogger(__name__)

_MAX_EPISODES = 4
"""Episodes running at once, as the run pool's workers: each may hold a sandbox and a
provider stream for as long as its agent works."""

Outcome = tuple[RunResult, TerminationReason, str | None]
"""An episode's grade, why its agent stopped, and the agent's error if any."""


class JobRunner:
    """Run each job's episodes in the background, a bounded number at a time."""

    def __init__(self, jobs: JobStore) -> None:
        self._jobs = jobs
        self._pool = ThreadPoolExecutor(max_workers=_MAX_EPISODES, thread_name_prefix='job')

    def submit(
        self,
        spec: JobCreate,
        dg: DeepGym,
        envs: Sequence[tuple[str, Environment | MultiTurnEnvironment]],
    ) -> JobSummary:
        """Queue a job and start its episodes: every environment's first repeat, then the
        second, so early results cover every environment.

        Args:
            spec: What the job runs; checked by the caller.
            dg: Client for the job's mode.
            envs: Each environment's name and loaded definition, in the job's order.

        Returns:
            The queued job.
        """
        job = self._jobs.create(spec, dg.backend)
        for repeat in range(spec.repeats):
            for name, env in envs:
                self._pool.submit(self._run, EpisodeKey(job.id, name, repeat), spec, dg, env)
        return job

    def shutdown(self) -> None:
        """Stop the pool; episodes still queued are failed as interrupted on the next start."""
        self._pool.shutdown(wait=False, cancel_futures=True)

    def _run(
        self,
        key: EpisodeKey,
        spec: JobCreate,
        dg: DeepGym,
        env: Environment | MultiTurnEnvironment,
    ) -> None:
        if not self._jobs.claim(key):
            return
        start = time.perf_counter()
        agent = AgentMeta(name=spec.agent, model=spec.model)
        try:
            if isinstance(env, Environment):
                outcome = self._attempt(key, spec, dg, env, agent)
            else:
                outcome = self._episode(key, spec, dg, env, agent)
        except Exception as exc:  # Recorded on the episode; the pool would otherwise drop it.
            logger.warning('Job episode %s failed: %s', key, exc)
            self._jobs.fail(key, error_type_for(exc), str(exc), elapsed_ms(start))
            return
        self._jobs.complete(key, *outcome, elapsed_ms(start))

    def _episode(
        self,
        key: EpisodeKey,
        spec: JobCreate,
        dg: DeepGym,
        env: MultiTurnEnvironment,
        agent: AgentMeta,
    ) -> Outcome:
        """Drive one traced session with the job's harness, then grade it."""
        harness = build_agent(spec)
        budget = Budget(max_turns=None, max_seconds=spec.max_seconds)
        with dg.trace(env, agent, variant=0) as traced:
            self._jobs.attach_trace(key, traced.trace_id)
            result, grade = play_episode(traced, harness, task=env.task, budget=budget)
        return grade, result.termination_reason, result.error

    def _attempt(
        self,
        key: EpisodeKey,
        spec: JobCreate,
        dg: DeepGym,
        env: Environment,
        agent: AgentMeta,
    ) -> Outcome:
        """Ask for one reply, grade the solution in it if it is whole, and trace both."""
        provenance = dg.provenance(env, agent, variant=0)
        answer = reply(spec, env.task)
        solution = extract_code(answer.text) if answer.termination == 'completed' else ''
        grade = _grade(dg, env, answer, solution)
        usage = response_usage(answer.response, AGENTS[spec.agent].provider)
        trace = _attempt_trace(env, provenance, answer, solution, grade, usage)
        write_trace(trace)
        self._jobs.attach_trace(key, trace.trace_id)
        return grade, answer.termination, answer.error


def _grade(dg: DeepGym, env: Environment, answer: Reply, solution: str) -> RunResult:
    """Grade a whole answer's solution; any other reply fails or has no verdict ungraded.

    A grading run that raises has no verdict (see :func:`error_result`), as in
    ``run_batch``, so the reply is still traced.
    """
    if answer.termination != 'completed':
        return unanswered_result(answer)
    try:
        return dg.run(env, solution)
    except Exception as exc:  # noqa: BLE001 - recorded on the result as its error type
        logger.warning('Grading %s failed: %s', env.name, exc)
        return error_result(exc)


def _attempt_trace(
    env: Environment,
    provenance: Provenance,
    answer: Reply,
    solution: str,
    grade: RunResult,
    usage: Usage | None,
) -> Trace:
    """The trace of one single-turn attempt: no step when no reply came back, else one
    step, applied only when the reply was whole and its solution graded, carrying the
    *usage* the reply reported. The usage is complete only when the response finished and
    reported it, as one the provider itself stopped at its output limit did; a request
    that got no reply, or a stream cut before its response finished, may have used more."""
    graded = answer.termination == 'completed'
    now = datetime.now(timezone.utc)
    steps = ()
    if answer.response:
        messages = (
            TraceMessage(role='user', content=env.task),
            TraceMessage(role='assistant', content=json_text(answer.response)),
        )
        step = TraceStep(
            index=1,
            action=Action(action_type='code', content=solution),
            messages=messages,
            observation=Observation(content='', step=1, done=True) if graded else None,
            applied=graded,
            error=answer.error,
            timestamp=now,
            duration_ms=grade.execution_time_ms,
            usage=usage,
        )
        steps = (step,)
    return Trace(
        trace_id=uuid4().hex,
        task=env.task,
        provenance=provenance,
        initial_observation=Observation(content='', step=0),
        steps=steps,
        result=grade,
        error=answer.error,
        usage_complete=usage is not None and not stream_cut(answer.response),
        finished_at=now,
    )
