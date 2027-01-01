"""Run job episodes on a background thread pool, each recorded as a trace.

A session environment's episode runs its agent harness through ``dg.trace``. A single-turn
attempt asks the model for one reply, grades the solution in it, and writes the same kind
of trace: the task as the user message, the full provider response as the assistant's,
the solution as the action, and the grade.
"""

from __future__ import annotations

import logging
import sqlite3
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

from deepgym.agents.base import Budget, TerminationReason, play_episode
from deepgym.console.job_agents import AGENTS, build_agent, reply, single_reply
from deepgym.console.job_maximum import JobMaximum
from deepgym.console.job_store import EpisodeKey, JobStore
from deepgym.console.runner import elapsed_ms
from deepgym.console.schemas import JobCreate, JobSummary
from deepgym.core import DeepGym
from deepgym.exceptions import error_type_for
from deepgym.harbor import HarborEnvironment
from deepgym.models import Environment, MultiTurnEnvironment, RunResult
from deepgym.traces import AgentMeta, Trace, TracedSession, write_trace
from deepgym.traces.completion import grade_and_trace, single_turn_prompt
from deepgym.who_waits import when_free

logger = logging.getLogger(__name__)

_MAX_EPISODES = 4
"""Episodes running at once, as the run pool's workers: each may hold a sandbox and a
provider stream for as long as its agent works."""

Outcome = tuple[RunResult, TerminationReason, str | None]
"""An episode's grade, why its agent stopped, and the agent's error if any."""


class _TracedError(Exception):
    """An error a session episode raised once its trace began: as it was raised (``raised``)
    and, for ``str()``, as the trace holds it, redacted with all the episode showed before.
    When the trace holds no error (its close raised once the episode was done, say),
    ``str()`` is the raised error's own text, redacted the same way."""

    def __init__(self, raised: Exception, traced: TracedSession) -> None:
        said = traced.trace.error
        super().__init__(traced.redact_error(str(raised)) if said is None else said)
        self.raised = raised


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
        maximum = JobMaximum(spec.model)  # one for all episodes, which remembers what it found
        for repeat in range(spec.repeats):
            for name, env in envs:
                key = EpisodeKey(job.id, name, repeat)
                self._pool.submit(self._run, key, spec, dg, env, maximum)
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
        maximum: JobMaximum,
    ) -> None:
        if not self._jobs.claim(key):
            return
        start = time.perf_counter()
        agent = AgentMeta(name=spec.agent, model=spec.model)
        try:
            if single_reply(env, spec.agent):
                outcome = self._attempt(key, spec, dg, env, agent, maximum)
            else:
                assert isinstance(env, MultiTurnEnvironment | HarborEnvironment)
                outcome = self._episode(key, spec, dg, env, agent, maximum)
        except Exception as exc:  # Recorded on the episode; the pool would otherwise drop it.
            raised = exc.raised if isinstance(exc, _TracedError) else exc
            error = self._jobs.fail(key, error_type_for(raised), str(exc), elapsed_ms(start))
            logger.warning('Job episode %s failed: %s', key, error)
            return
        self._jobs.complete(key, *outcome, elapsed_ms(start))

    def _episode(
        self,
        key: EpisodeKey,
        spec: JobCreate,
        dg: DeepGym,
        env: MultiTurnEnvironment | HarborEnvironment,
        agent: AgentMeta,
        maximum: JobMaximum,
    ) -> Outcome:
        """Drive one traced session with the job's harness, then grade it. Whether it ends
        or raises, the episode keeps what its trace counted, and its error, its agent's as it
        stopped or one it raised, is kept as hidden as the trace holds it, or would: redacted
        with all the episode showed (see :class:`_TracedError`). One that got no session,
        such as one whose sandbox never started, is recorded as having asked no model
        anything."""
        budget = Budget(
            max_turns=spec.max_turns, max_seconds=spec.max_seconds, max_cost_usd=spec.max_cost_usd
        )
        try:
            harness = build_agent(spec, maximum)
            traced = when_free(dg.trace, env, agent, variant=0)
        except Exception:
            self._record_totals(key, None)
            raise
        try:
            with traced:
                try:
                    self._jobs.attach_trace(key, traced.trace_id)
                    result, grade = play_episode(traced, harness, task=env.task, budget=budget)
                finally:
                    self._record_totals(key, traced.trace)
        except Exception as exc:
            raise _TracedError(exc, traced) from exc
        error = None if result.error is None else traced.redact_error(result.error)
        return grade, result.termination_reason, error

    def _attempt(
        self,
        key: EpisodeKey,
        spec: JobCreate,
        dg: DeepGym,
        env: Environment,
        agent: AgentMeta,
        maximum: JobMaximum,
    ) -> Outcome:
        """Ask for one reply, grade the solution in it if it is whole, and trace both, the
        reply priced with the job's prices when it has them. The reply's error is kept as
        the trace holds it, redacted with the reply and its grade."""
        provenance = dg.provenance(env, agent, variant=0)
        prompt = single_turn_prompt(env)
        answer = reply(spec, prompt, maximum)
        trace, grade = grade_and_trace(
            dg, env, provenance, answer, AGENTS[spec.agent].provider, spec.prices, prompt=prompt
        )
        write_trace(trace)
        self._jobs.attach_trace(key, trace.trace_id)
        self._record_totals(key, trace)
        return grade, answer.termination, trace.error

    def _record_totals(self, key: EpisodeKey, trace: Trace | None) -> None:
        """Store what *trace* counted on its episode; without a trace, that the episode
        asked no model anything. A write that fails is logged, never raised: it runs as the
        episode ends, where its error would replace the episode's own grade or error. The
        episode then keeps no totals, and its trace, if it has one, still has them."""
        try:
            if trace is None:
                self._jobs.record_no_model_call(key)
            else:
                self._jobs.record_totals(key, trace)
        except sqlite3.Error as exc:
            logger.warning('Totals of job episode %s were not stored: %s', key, exc)
