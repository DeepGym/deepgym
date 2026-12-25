"""Check a Harbor task before any model runs: build its image, then grade its
solution/solve.sh and the empty answer, each in fresh sandboxes from that build, as runs
are graded.

:func:`check_task` judges both runs by the QA gate's rules for ``reference_passes`` and
``empty_fails`` (see :func:`~deepgym.qa.checks.run_verdicts`): the reference must score
1.0 and the empty answer 0.0, and a run without a verdict is inconclusive. An image that
does not build or that its registry has no public copy of, or a task refused before its
build (one E2B can't run as it asks), fails the ``image`` check and nothing is graded; E2B
failing while it builds (unreachable, a 5xx or 429 answer, our key or payment refused)
leaves that check inconclusive instead. Each step writes a log: what E2B printed while it
built the image, then for each run what its script printed, and its grade with what
tests/test.sh printed.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from deepgym.error_text import error_text
from deepgym.exceptions import DeepGymError, is_infrastructure_failure
from deepgym.models import RunResult
from deepgym.qa.checks import earns_nothing, run_verdicts
from deepgym.qa.report import QACheck, QAStatus
from deepgym.sandbox import error_result
from deepgym.sandboxes.registry import no_public_image

if TYPE_CHECKING:
    from deepgym.harbor.agent import AgentRun
    from deepgym.harbor.environment import HarborEnvironment
    from deepgym.harbor.grade_gym import GradeGym, Phases

_BUILD_LOG = 'build.log'
_LOG_FILES = (
    _BUILD_LOG,
    *(f'{run}-{step}.log' for run in ('reference', 'empty') for step in ('solve', 'grade')),
)
"""Every file a check writes in its log folder. It deletes them first, so no log of an
earlier check is left beside the new ones."""


def check_task(env: HarborEnvironment, gym: GradeGym, logs: Path) -> list[QACheck]:
    """Build *env*'s image on *gym*, then grade its solution/solve.sh and the empty answer
    from that build, writing each step's log in the folder *logs*.

    Returns:
        ``image``; once the image is built, ``reference_passes`` and ``empty_fails``.
    """
    logs.mkdir(parents=True, exist_ok=True)
    for name in _LOG_FILES:
        (logs / name).unlink(missing_ok=True)
    try:
        phases = gym.build(env)
    except Exception as exc:
        if no_public_image(exc):  # the task names an image no one can pull
            status: QAStatus = 'fail'
        elif is_infrastructure_failure(exc):  # E2B or the registry failed, not the task
            status = 'inconclusive'
        elif isinstance(exc, DeepGymError):  # a failed build, or a task refused before one
            status = 'fail'
        else:
            raise
        said = error_text(exc)
        _write(logs / _BUILD_LOG, [*gym.build_log, f'No image was built: {said}'])
        return [QACheck(name='image', status=status, details=f'not built: {said}')]
    agent, grader, _ = phases
    images = f'agent image {agent.image}, grader image {grader.image}'
    _write(logs / _BUILD_LOG, [*gym.build_log, images])
    image = QACheck(name='image', status='pass', details=images)
    script = env.reference_solution
    reference = None if script is None else _graded_run(gym, phases, script, logs, 'reference')
    empty = _graded_run(gym, phases, '', logs, 'empty')
    if reference is None:
        details = 'the task has no solution/solve.sh to run'
        missing = QACheck(name='reference_passes', status='inconclusive', details=details)
        return [image, missing, earns_nothing('empty_fails', empty)]
    # The middle check, deterministic, needs more than the one reference run.
    passes, _, fails = run_verdicts([reference, empty], runs=1)
    return [image, passes, fails]


def _graded_run(gym: GradeGym, phases: Phases, script: str, logs: Path, run: str) -> RunResult:
    """Run *script* as a run's agent on *phases*' build, grade what it left as a run is
    graded, and write the solve and grade logs of *run*."""
    _, grader, _ = phases
    start = time.perf_counter()
    agent: AgentRun | None = None
    try:
        with gym.agent_phase(phases, script) as ran:
            if isinstance(ran, RunResult):
                result = ran
            else:
                agent = ran
                result = grader.grade_submission(gym, agent, start)
    except Exception as exc:  # as a batch turns a run that raised into its result
        result = error_result(exc)
    _write(logs / f'{run}-solve.log', _solve_log(agent))
    _write(logs / f'{run}-grade.log', _grade_log(result))
    return result


def _solve_log(agent: AgentRun | None) -> list[str]:
    """How the script ended, then what it printed."""
    if agent is None:
        return ['The run ended before the script left anything to grade: see the grade log.']
    ended = 'stopped at the agent timeout' if agent.timed_out else f'exit {agent.exit_code}'
    return [f'The script ended: {ended}', '', agent.output]


def _grade_log(result: RunResult) -> list[str]:
    """The run's grade and reward components, then what tests/test.sh printed."""
    if result.has_verdict:
        lines = [f'Score {result.score}: {result.output}']
    else:
        lines = [f'No verdict ({result.error_type}): {result.output}']
    if result.reward_components:
        lines.append(f'Reward components: {result.reward_components}')
    return [*lines, '', result.stderr]


def _write(path: Path, lines: Sequence[str]) -> None:
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
