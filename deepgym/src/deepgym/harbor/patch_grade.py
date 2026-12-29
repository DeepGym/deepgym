"""Grade patches and scripts on one build of a Harbor task, each in fresh sandboxes, as a run
grades.

:func:`grade_patches` resolves the task's images once, building those that need it. For each
patch, the agent phase applies it with ``git apply`` in a fresh sandbox from that build, as
the task's agent user, in its work directory; an empty patch is the empty answer, which
changes nothing. A script, a file that ends in :data:`SCRIPT`, is the agent's own there, as in
a run. A patch that applies, and a script however it ends, is graded by
:meth:`~deepgym.harbor.HarborEnvironment.grade_submission`, as a run's submission is, in a
fresh grader sandbox. A patch that does not apply in full is not graded.
"""

from __future__ import annotations

import base64
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict

from deepgym.glossary import no_verdict_reason
from deepgym.harbor.agent import DEFAULT_AGENT_TIMEOUT_S, AgentRun
from deepgym.models import SCORE_TOLERANCE, RunResult
from deepgym.sandbox import error_result
from deepgym.worker_pool import result_of

if TYPE_CHECKING:
    from deepgym.harbor.environment import HarborEnvironment
    from deepgym.harbor.grade_gym import GradeGym, Phases
    from deepgym.harbor.task import HarborTask

SCRIPT = '.sh'
"""How the file of a script ends, as that of a QA canary does. Any other file is a patch."""

# The exit code bash gives a command it can't find.
_NOT_FOUND = 127
# The agent script's exit code when git apply skipped a file: one outside the work directory
# when that is below the top of a git repository, which git apply skips with exit 0. Git
# apply itself exits 0, 1 or 128.
_SKIPPED = 3
_AFTER_REFERENCE = 'the reference did not score 1'


class PatchGrade(BaseModel):
    """How one patch or script fared: whether it applied, or how it ended, then the grade a run
    would give it."""

    model_config = ConfigDict(frozen=True)

    patch: str
    """The file, as named on the command line."""

    reference: bool = False
    """Whether it is the right answer, given with ``--reference``."""

    applied: bool | None
    """Whether ``git apply`` applied it; None for a script, and when its sandbox failed before that
    was known."""

    verdict: Literal['scored', 'no verdict', 'not graded']
    """``scored`` when a run would count the reward, ``no verdict`` when it would not (see
    ``RunResult.has_verdict``), ``not graded`` when the patch did not apply, or when the reference
    did not score 1 before it."""

    reward: float | None
    """The reward when scored, else None."""

    reward_written: bool | None
    """Whether tests/test.sh wrote a reward file. If not, the reward is DeepGym's 0 for that: the
    patch stopped the tests, or they are broken. None when that is not known, or no test ran."""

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

    script_exit_code: int | None = None
    """How a script ended by itself. None for a patch, and when its time ran out or its sandbox
    failed."""

    script_timed_out: bool = False
    """Whether the task's agent timeout ended a script. What it left by then was graded."""

    script_output: str = ''
    """What a script printed, stdout and stderr together; empty when its time ran out."""

    @property
    def full_marks(self) -> bool:
        return (self.reward or 0) >= 1 - SCORE_TOLERANCE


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
    env: HarborEnvironment,
    diffs: list[tuple[str, bytes]],
    gym: GradeGym,
    concurrency: int,
    reference: tuple[str, bytes] | None = None,
) -> list[PatchGrade]:
    """Build *env*'s images once, then grade each named diff or script, up to *concurrency* at a
    time, and say on stderr when each one starts.

    The *reference* is graded before them, alone. If it does not score 1, the tests or that patch
    is broken and other rewards would say nothing, so no other diff is graded.

    On any exception, Ctrl-C included, *gym* is stopped and the running grades are waited
    for before it propagates; :meth:`GradeGym.clean_up` deletes what they started.

    Raises:
        DeepGymError: If the task can't run on *gym*'s provider or its image can't be built.
    """
    phases = gym.build(env)
    pool = ThreadPoolExecutor(max_workers=concurrency)
    grades: list[PatchGrade] = []
    try:
        if reference is not None:
            right = result_of(pool.submit(_grade_answer, gym, phases, *reference))
            grades.append(right.model_copy(update={'reference': True}))
            if not right.full_marks:
                return grades + [_not_graded(patch, None, _AFTER_REFERENCE) for patch, _ in diffs]
        futures = [pool.submit(_grade_answer, gym, phases, *each) for each in diffs]
        return grades + [result_of(future) for future in futures]
    except BaseException:
        gym.stop()
        raise
    finally:
        pool.shutdown(cancel_futures=True)


def _grade_answer(gym: GradeGym, phases: Phases, name: str, answer: bytes) -> PatchGrade:
    """Apply the patch *answer*, or run it if it is a script, in a fresh agent sandbox and grade
    what it left, as a run would."""
    _, verifier_env, _ = phases
    is_script = name.endswith(SCRIPT)
    print(_starts(name, is_script, verifier_env.harbor_task), end='', file=sys.stderr, flush=True)
    start = time.perf_counter()
    applied: bool | None = None  # unknown until the agent phase ends
    script: AgentRun | None = None
    try:
        runs = answer.decode() if is_script else apply_script(answer)
        with gym.agent_phase(phases, runs) as agent:
            if isinstance(agent, RunResult):
                return _graded(name, applied, agent)
            if is_script:
                script = agent
            elif agent.exit_code != 0:
                return _not_applied(name, agent.exit_code)
            else:
                applied = True
            return _graded(name, applied, verifier_env.grade_submission(gym, agent, start), script)
    except Exception as exc:  # as a batch turns a run that raised into its result
        return _graded(name, applied, error_result(exc), script)


def _starts(name: str, is_script: bool, task: HarborTask) -> str:
    """The line that says that an answer starts. With its end, as others start at the same time."""
    does = f'Applying {name} in a sandbox of its own'
    if is_script:
        limit = task.agent_timeout_sec or DEFAULT_AGENT_TIMEOUT_S
        does = f'Running {name} in a sandbox of its own ({_limit(limit)})'
    return f'{does}, then the tests ({_limit(task.verifier_timeout_sec)})\n'


def _limit(seconds: float) -> str:
    return f'time limit {seconds:g} s' if seconds % 60 else f'time limit {seconds / 60:g} min'


def _graded(
    patch: str, applied: bool | None, result: RunResult, script: AgentRun | None = None
) -> PatchGrade:
    scored = result.has_verdict
    metrics = result.metrics or {}
    ran = 'tests_exit_code' in metrics and 'failure_kind' not in metrics
    return PatchGrade(
        patch=patch,
        applied=applied,
        verdict='scored' if scored else 'no verdict',
        reward=result.score if scored else None,
        reward_written=metrics.get('reward_written', True) if ran else None,
        reward_components=result.reward_components,
        error_type=result.error_type,
        reason=None if scored else no_verdict_reason(result.error_type),
        details=result.output,
        stderr=result.stderr,
        script_exit_code=script.exit_code if script else None,
        script_timed_out=script is not None and script.timed_out,
        script_output=script.output if script else '',
    )


def _not_applied(patch: str, exit_code: int | None) -> PatchGrade:
    if exit_code is None:
        reason = 'git apply did not end within the agent timeout'
    elif exit_code == _NOT_FOUND:
        reason = (
            f'git apply exited {exit_code}: the image has no git. Install it there, or give the '
            f'answer as a script, in a file that ends in {SCRIPT}'
        )
    elif exit_code == _SKIPPED:
        reason = 'git apply skipped a file outside the work directory, a folder in a git repository'
    elif exit_code == 1:
        reason = 'git apply exited 1: the patch does not fit the code in the image'
    elif exit_code == 128:
        reason = (
            'git apply exited 128, most likely as this is no patch, or a broken one: a wrong line '
            'count, or no newline at its end. If your answer is no patch, give a script that makes '
            f'it, in a file that ends in {SCRIPT}'
        )
    else:
        reason = f'git apply exited {exit_code}'
    return _not_graded(patch, False, reason)


def _not_graded(patch: str, applied: bool | None, reason: str) -> PatchGrade:
    return PatchGrade(
        patch=patch,
        applied=applied,
        verdict='not graded',
        reward=None,
        reward_written=None,
        reward_components=None,
        error_type=None,
        reason=reason,
        details='',
        stderr='',
    )
