"""Whether a run without a verdict is the gym's doing or the sandbox provider's. Its error does not
tell for certain, so QA asks the provider."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Sequence
from operator import itemgetter
from types import SimpleNamespace
from typing import TYPE_CHECKING, TypeVar

from deepgym.exceptions import ProviderUnavailableError, SandboxError
from deepgym.judge import judges_at_once, local_isolation
from deepgym.models import Action, Environment, MultiTurnEnvironment, Observation, RunResult
from deepgym.qa.checks import play_actions
from deepgym.qa.evidence import SANDBOX_ERRORS, first_line, lost_run, verifier_broke
from deepgym.qa.report import Outage, QACheck, QAReport
from deepgym.sandbox import error_result
from deepgym.worker_pool import WorkerPool, in_thread

if TYPE_CHECKING:
    from deepgym.core import DeepGym
    from deepgym.harbor import HarborEnvironment
    from deepgym.harbor.agent import AgentRun
    from deepgym.models import Trajectory

_PAUSE_S = 5.0
"""How long the provider has to fail before it counts as down: the network may be gone for a moment
only."""

_RUNS = 10
"""How many runs QA makes at once where each has a sandbox of its own."""

_EPISODES = 4
"""How many episodes QA plays at once where each has a machine of its own."""

_ACTED = RunResult(
    score=1.0,
    passed=True,
    output='',
    stderr='',
    exit_code=0,
    execution_time_ms=0.0,
    sandbox_id='',
)
"""Stands for a run that came to its end, where nothing grades it."""

_Env = Environment | MultiTurnEnvironment
_T = TypeVar('_T')


class QAClient:
    """The client that QA checks one gym with. When a run gets no verdict, it asks the provider
    whether it works (see :meth:`~deepgym.core.DeepGym.try_provider`):

    * If not, that is an outage. Nothing else of the gym is run: each later run is answered here.
    * If so, the run is made once more, as one request may have been lost. If that is lost too,
      the provider is asked again. If it still works, or the sandbox died, the gym is why, and QA
      goes on. The provider is not asked again before a run was judged.

    A public image registry that does not answer ends the gym so too. In local mode the provider is
    this machine. Whether a sandbox works on it is known before the first run, so none is made
    where none does.
    """

    def __init__(self, dg: DeepGym) -> None:
        self._dg = dg
        self.provider_down = False
        """Whether the provider does not work, so that no other gym can be checked either."""
        self._failure = ''
        """What it, or the registry, failed with."""
        self._judged = self._own_loss = self._works = False

    def __getattr__(self, name: str) -> object:
        return getattr(self._dg, name)

    @property
    def stopped(self) -> str:
        """What the provider or the registry failed with, so that nothing else of the gym is run.
        Empty while they work."""
        return self._failure

    def run_batch(
        self, env: Environment, outputs: Sequence[str], **options: object
    ) -> SimpleNamespace:
        """The ``results`` of *outputs*, as :meth:`~deepgym.core.DeepGym.run_batch` has them. In
        local mode this machine may allow fewer at once (see
        :func:`~deepgym.judge.judges_at_once`)."""
        if self._dg.backend == 'local':
            options = {'max_parallel': judges_at_once(_RUNS), **options}

        def make(some: Sequence[str]) -> list[RunResult]:
            return self._dg.run_batch(env, some, **options).results

        return SimpleNamespace(results=self._settled(env, outputs, make))

    def run(self, env: Environment, output: str) -> RunResult:
        """:meth:`~deepgym.core.DeepGym.run`."""
        return self._single(env, lambda: self._dg.run(env, output), lambda result: result)

    def run_episode(
        self, env: MultiTurnEnvironment, agent: Callable[[Observation], Action]
    ) -> tuple[Trajectory, RunResult]:
        """:meth:`~deepgym.core.DeepGym.run_episode`. A second episode starts with what *agent* did
        in the first, whatever it is shown."""
        done: list[Action] = []

        def play() -> tuple[Trajectory, RunResult]:
            before = iter(tuple(done))

            def act(seen: Observation) -> Action:
                if (action := next(before, None)) is None:
                    done.append(action := agent(seen))
                return action

            return self._dg.run_episode(env, act)

        return self._single(env, play, itemgetter(1))

    def run_episodes(
        self, env: MultiTurnEnvironment, plans: Sequence[Sequence[Action]]
    ) -> Iterator[tuple[Trajectory | None, RunResult]]:
        """An episode for each of *plans*, which takes its actions, in their order. One that got
        lost has no trajectory.

        No more than :data:`_EPISODES` are played at a time, and in local mode only one. The next
        ones start when all of these are over and taken: then a provider that fails is asked before
        more runs are lost, and only these, with their screenshots, are kept. Those that are made
        once more go one at a time.
        """
        # In local mode all of them have the ports and the files of this machine.
        at_once = 1 if self._dg.backend == 'local' else _EPISODES
        trajectories: dict[int, Trajectory | None] = {}

        def make(some: Sequence[int]) -> list[RunResult]:
            # The first try may have got lost because the account allows fewer sandboxes at once.
            again = some[0] in trajectories
            with WorkerPool(1 if again else at_once) as pool:
                played = pool.map(lambda at: play_actions(env, plans[at], self._dg), some)
            trajectories.update(zip(some, (trajectory for trajectory, _ in played)))
            return [result for _, result in played]

        for start in range(0, len(plans), at_once):
            some = range(len(plans))[start : start + at_once]
            for at, result in zip(some, self._settled(env, some, make)):
                yield trajectories.pop(at, None), result

    def run_agent_phase(self, env: HarborEnvironment, script: str) -> AgentRun | RunResult:
        """:meth:`~deepgym.harbor.environment.HarborEnvironment.run_agent_phase`."""
        return self._single(
            env,
            lambda: env.run_agent_phase(self._dg, script),
            lambda left: left if isinstance(left, RunResult) else _ACTED,
        )

    def _single(self, env: _Env, make: Callable[[], _T], grade: Callable[[_T], RunResult]) -> _T:
        """What *make* gives, whose result is its *grade*, or raises."""
        ended: list[_T | Exception] = []

        def attempt(_: Sequence[None]) -> list[RunResult]:
            try:
                ended.append(in_thread(make))
            except Exception as exc:
                ended.append(exc)
                return [lost_run(exc)]
            return [grade(ended[-1])]

        (result,) = self._settled(env, [None], attempt)
        if not ended:  # it was not made
            raise ProviderUnavailableError(result.output)
        if isinstance(ended[-1], Exception):
            raise ended[-1]
        return ended[-1]

    def _settled(
        self, env: _Env, asked: Sequence[_T], make: Callable[[Sequence[_T]], Sequence[RunResult]]
    ) -> list[RunResult]:
        """The results that *make* gives for what is *asked*, or what is known without asking."""
        # Local mode refuses a benchmark's own runner whatever works here, and says why.
        if self._dg.backend == 'local' and not hasattr(env, 'run_with_deepgym'):
            self._failure = _no_local_sandbox()
            self.provider_down = bool(self._failure)
        if self._failure:
            return [error_result(ProviderUnavailableError(self._failure)) for _ in asked]
        results = list(make(asked))
        lost = self._unjudged(results)
        if lost and not self._works and self._dg.backend != 'local':
            self._works = True
            again = [] if self.is_down(env) else [at for at in lost if _was_lost(results[at])]
            if again:
                for at, result in zip(again, make([asked[at] for at in again])):
                    results[at] = result
                if any(_was_lost(results[at]) for at in again):
                    self.is_down(env)
            # Also if nothing was made again: some of them may have been judged.
            self._unjudged(results)
        gone = next((run.output for run in results if run._no_provider), '')
        self._failure = self._failure or gone
        if self._failure:  # explains a lost run, but not a verifier that broke in its sandbox
            self._own_loss |= any(map(verifier_broke, results))
        else:
            self._own_loss |= any(not run.has_verdict for run in results)
        return results

    def is_down(self, env: _Env) -> bool:
        """Whether the provider does not work, asked under *env*. One that fails at once is asked
        again :data:`_PAUSE_S` seconds later."""
        until = time.monotonic() + _PAUSE_S
        while True:
            try:
                in_thread(self._dg.try_provider, env)
            except ProviderUnavailableError:  # the registry of our own image, not each gym's
                return False
            except Exception as exc:
                failure = lost_run(exc).output or type(exc).__name__
            else:
                return False
            if (left := until - time.monotonic()) <= 0:
                self.provider_down, self._failure = True, failure
                return True
            time.sleep(left)

    def _unjudged(self, results: Sequence[RunResult]) -> list[int]:
        """Which of *results* have no verdict. If any has one, the provider may be asked again."""
        lost = [at for at, run in enumerate(results) if not run.has_verdict]
        if len(lost) < len(results):
            self._judged, self._works = True, False
        return lost

    def told(self, checks: list[QACheck]) -> list[QACheck]:
        """The *checks* to report: a single one if nothing was judged, for want of a sandbox, and
        nothing showed of the gym. A check may fail without a run."""
        shown = self._judged or self._own_loss or any(c.status == 'fail' for c in checks)
        if not self._failure or shown:
            return checks
        details = f'nothing was judged, for want of a sandbox: {self._failure}'
        reason = first_line(self._failure)
        return [
            QACheck(name='reference_passes', status='inconclusive', details=details, reason=reason)
        ]

    def noted(self, report: QAReport) -> QAReport:
        """*report*, with the ``outage`` if only that kept QA from deciding: no check failed, no
        verifier broke, and no run was lost while the provider worked. Each shows something of
        the gym."""
        if not self._failure or self._own_loss or report.status == 'fail':
            return report
        outage = Outage(at=report.created_at, why=first_line(self._failure))
        checks = self.told(report.checks)
        return report.model_copy(update={'checks': checks, 'outage': outage}).redacted()


def _no_local_sandbox() -> str:
    """Why no run can be made on this machine and what to do, or '' where one can."""
    try:
        local_isolation([])
    except SandboxError as exc:
        return str(exc)
    return ''


def _was_lost(run: RunResult) -> bool:
    """Whether *run* may have been lost on its way, so that another may be judged. A sandbox that
    died was not: the provider knows that it stopped, and what ran in it may be why."""
    return run.error_type in SANDBOX_ERRORS and not run._sandbox_died
