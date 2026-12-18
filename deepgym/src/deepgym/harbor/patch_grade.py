"""Grade patch files on one build of a Harbor task, each in fresh sandboxes, as a run grades.

:func:`grade_patches` resolves the task's images once, building those that need it. For each
patch, the agent phase applies it with ``git apply`` in a fresh sandbox from that build, as
the task's agent user, in its work directory; an empty patch is the empty answer, which
changes nothing. A patch that applies is graded by
:meth:`~deepgym.harbor.HarborEnvironment.grade_submission`, as a run's submission is, in a
fresh grader sandbox. A patch that does not apply in full is not graded.
"""

from __future__ import annotations

import base64
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict

from deepgym.glossary import no_verdict_reason
from deepgym.models import RunResult
from deepgym.sandbox import error_result

if TYPE_CHECKING:
    from deepgym.harbor.environment import HarborEnvironment
    from deepgym.harbor.grade_gym import GradeGym, Phases

# The exit code bash gives a command it can't find.
_NOT_FOUND = 127
# The agent script's exit code when git apply skipped a file: one outside the work directory
# when that is below the top of a git repository, which git apply skips with exit 0. Git
# apply itself exits 0, 1 or 128.
_SKIPPED = 3


class PatchGrade(BaseModel):
    """How one patch fared: whether it applied, then the grade a run would give it."""

    model_config = ConfigDict(frozen=True)

    patch: str
    """The patch file, as named on the command line."""

    applied: bool | None
    """Whether ``git apply`` applied it; None when its sandbox failed before that was known."""

    verdict: Literal['scored', 'no verdict', 'not graded']
    """``scored`` when a run would count the reward, ``no verdict`` when it would not (see
    ``RunResult.has_verdict``), ``not graded`` when the patch did not apply."""

    reward: float | None
    """The reward when scored, else None."""

    reward_components: dict[str, float] | None
    """The run's reward components, one per number in the reward.json tests/test.sh wrote."""

    error_type: str | None
    """The run's ``error_type``."""

    reason: str | None
    """Why there is no verdict, or why the patch was not graded, in plain words."""

    details: str
    """What the run said about the grade (its ``output``); empty when not graded."""

    stderr: str
    """The run's ``stderr``, for a graded patch what tests/test.sh printed; empty when not
    graded."""


def apply_script(diff: bytes) -> str:
    """Return the agent script that applies *diff* with ``git apply`` in its work directory,
    or for an empty diff the empty answer. It exits with git apply's code, or
    ``_SKIPPED`` when git apply skipped a file."""
    if not diff.strip():
        return ''
    encoded = base64.b64encode(diff).decode('ascii')
    # git apply --verbose starts a line with "Skipped patch '" for each file it skips; in the
    # C locale, so in English whatever the image sets.
    return (
        f"said=$(echo '{encoded}' | base64 -d | LC_ALL=C git apply --verbose - 2>&1) || exit\n"
        f"case $'\\n'\"$said\" in *$'\\n'\"Skipped patch '\"*) exit {_SKIPPED} ;; esac\n"
    )


def grade_patches(
    env: HarborEnvironment, diffs: list[tuple[str, bytes]], gym: GradeGym, concurrency: int
) -> list[PatchGrade]:
    """Build *env*'s images once, then grade each named diff, up to *concurrency* at a time.

    On any exception, Ctrl-C included, *gym* is stopped and the running grades are waited
    for before it propagates; :meth:`GradeGym.clean_up` deletes what they started.

    Raises:
        DeepGymError: If the task can't run on *gym*'s provider or its image can't be built.
    """
    phases = gym.build(env)
    pool = ThreadPoolExecutor(max_workers=concurrency)
    try:
        futures = [pool.submit(_grade_patch, gym, phases, patch, diff) for patch, diff in diffs]
        return [future.result() for future in futures]
    except BaseException:
        gym.stop()
        raise
    finally:
        pool.shutdown(cancel_futures=True)


def _grade_patch(gym: GradeGym, phases: Phases, patch: str, diff: bytes) -> PatchGrade:
    """Apply *diff* in a fresh agent sandbox and grade what it left, as a run would."""
    agent_env, verifier_env, snapshot = phases
    start = time.perf_counter()
    applied: bool | None = None  # unknown until the agent phase ends
    try:
        with ExitStack() as snapshots:
            agent = agent_env.run_agent_phase(
                gym, apply_script(diff), snapshots=snapshots if snapshot else None
            )
            if isinstance(agent, RunResult):
                return _graded(patch, applied, agent)
            if agent.snapshot:
                gym.track_snapshot(agent.snapshot.template)
            if agent.exit_code != 0:
                return _not_applied(patch, agent.exit_code)
            applied = True
            return _graded(patch, applied, verifier_env.grade_submission(gym, agent, start))
    except Exception as exc:  # as a batch turns a run that raised into its result
        return _graded(patch, applied, error_result(exc))


def _graded(patch: str, applied: bool | None, result: RunResult) -> PatchGrade:
    scored = result.has_verdict
    return PatchGrade(
        patch=patch,
        applied=applied,
        verdict='scored' if scored else 'no verdict',
        reward=result.score if scored else None,
        reward_components=result.reward_components,
        error_type=result.error_type,
        reason=None if scored else no_verdict_reason(result.error_type),
        details=result.output,
        stderr=result.stderr,
    )


def _not_applied(patch: str, exit_code: int | None) -> PatchGrade:
    if exit_code is None:
        reason = 'git apply did not end within the agent timeout'
    elif exit_code == _NOT_FOUND:
        reason = f'git apply exited {exit_code}: the image has no git'
    elif exit_code == _SKIPPED:
        reason = 'git apply skipped a file outside the work directory, a folder in a git repository'
    else:
        reason = f'git apply exited {exit_code}'
    return PatchGrade(
        patch=patch,
        applied=False,
        verdict='not graded',
        reward=None,
        reward_components=None,
        error_type=None,
        reason=reason,
        details='',
        stderr='',
    )
