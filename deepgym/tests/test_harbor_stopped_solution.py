"""A Harbor solution stopped at the agent's time limit did not finish its work. A slow machine
causes that too, so for the reference it is no evidence, unless it earned full marks."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from deepgym.core import DeepGym
from deepgym.models import Environment, RunResult
from deepgym.qa import QAOptions, run_qa
from deepgym.qa.checks import run_verdicts
from tests.harbor_grade_support import E2B, check_command, e2b_fixture, stub_registry  # noqa: F401
from tests.test_harbor import BUILT
from tests.test_harbor_check import _rewards
from tests.test_qa_no_verdict import _FULL, _ZERO, _judged
from tests.test_sandboxes import FakeSandbox

_SAID = 'It was stopped at its time limit, which a slow machine can cause too'


def _stopped(score: float, error_type: str | None = None) -> RunResult:
    metrics = {'agent_exit_code': None, 'tests_exit_code': 1}
    return _judged(score, error_type).model_copy(update={'truncated': True, 'metrics': metrics})


@pytest.mark.parametrize(
    ('reward', 'code', 'summary'),
    [
        ('0', 2, 'task: INCONCLUSIVE  reference -, empty 0.00'),
        ('0.4', 2, 'task: INCONCLUSIVE  reference -, empty 0.00'),
        ('1', 0, 'task: PASS  reference 1.00, empty 0.00'),
    ],
)
def test_check_blames_no_task_for_a_solution_it_stopped(
    e2b: E2B,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    reward: str,
    code: int,
    summary: str,
) -> None:
    _rewards(e2b, reward, '0')
    grade = e2b.act

    def outrun_the_limit(box: FakeSandbox, solution: bytes) -> None:
        grade(box, solution)
        if solution:  # the empty answer has none
            e2b.exits[solution] = None

    e2b.act = outrun_the_limit

    assert check_command(monkeypatch, tmp_path) == code

    out = capsys.readouterr().out
    assert out.startswith(summary)
    assert (_SAID in out) == (code == 2)


@pytest.mark.parametrize(
    ('run', 'reference', 'empty'),
    [
        (_stopped(0), 'inconclusive', 'pass'),
        (_stopped(0.4), 'inconclusive', 'fail'),
        # Its tests found no reward, or ran out of time too. It was stopped before that.
        (_stopped(0, 'policy_sandbox_failure'), 'inconclusive', 'pass'),
        (_stopped(0, 'solution_timeout'), 'inconclusive', 'pass'),
        (_stopped(1), 'pass', 'fail'),
        # It came to its own end, or was cut short by something else, such as its step limit.
        (_ZERO.model_copy(update={'metrics': {'agent_exit_code': 1}}), 'fail', 'pass'),
        (_ZERO.model_copy(update={'truncated': True}), 'fail', 'pass'),
    ],
)
def test_only_the_reference_may_be_stopped(run: RunResult, reference: str, empty: str) -> None:
    passes, _, nothing = run_verdicts([run, run], runs=1)

    assert (passes.status, nothing.status) == (reference, empty)
    assert (_SAID in passes.details) == (reference == 'inconclusive')


@pytest.mark.parametrize('score', [0, 0.4])
def test_a_right_answer_that_is_always_stopped_leaves_its_control_open(
    tmp_path: Path, local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch, score: float
) -> None:
    """It names no error, as a verifier that breaks by itself may, but nothing broke here."""
    task = tmp_path / 'task'
    shutil.copytree(BUILT, task)
    for path, script in {
        'solution/solve.sh': 'echo hello > hello.txt\n',
        'controls/must_pass/other.sh': 'printf "hello\\n" > hello.txt\n',
    }.items():
        (task / path).parent.mkdir(parents=True)
        (task / path).write_text(script)

    def run(env: Environment, answer: str, **kwargs: object) -> RunResult:
        if 'printf' in answer:
            return _stopped(score)
        return _FULL if answer == env.reference_solution else _ZERO

    monkeypatch.setattr(local_dg, 'run', run)

    report = run_qa(task, local_dg, QAOptions(reruns=1))

    checks = {check.name: check for check in report.checks}
    assert (checks['reference_passes'].status, report.status) == ('pass', 'inconclusive')
    assert checks['controls'].details.startswith('must_pass/other.sh: 2 of 2 runs not counted')
