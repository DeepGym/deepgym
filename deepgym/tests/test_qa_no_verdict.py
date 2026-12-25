"""A run that nothing judged counts neither for nor against a gym; a real failure still fails it."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import NoReturn

import pytest

from deepgym.core import DeepGym, build_batch_result
from deepgym.exceptions import SandboxError
from deepgym.factory.scaffold import scaffold
from deepgym.models import BatchResult, Environment, RunResult
from deepgym.qa import QAOptions, run_qa
from deepgym.qa.controls import controls_check
from deepgym.sandbox import error_result
from tests.test_harbor import BUILT, HELLO

_SAID = 'the total is off by one'


def _judged(score: float, error_type: str | None = None, exit_code: int = 1) -> RunResult:
    return RunResult(
        score=score,
        passed=score == 1,
        output=_SAID,
        stderr='',
        exit_code=exit_code,
        execution_time_ms=0,
        sandbox_id='stand-in',
        error_type=error_type,
    )


_FULL, _ZERO = _judged(1), _judged(0)
_CRASHED = _judged(0, 'solution_error')  # the answer's own fault, so a judged 0
_BROKE = _judged(0, exit_code=2)  # the verifier's own error, so no verdict
_LOST = error_result(SandboxError('the provider is down'))
# The glossary's words for the last two.
_VERIFIER_BROKE = (
    'The verifier crashed, could not be uploaded, or printed no valid verdict, so it judged nothing'
)
_SANDBOX_FAILED = (
    'The sandbox failed (it died, was evicted or could not run the code), so the verifier could '
    'not judge the episode'
)


def _down(*args: object, **kwargs: object) -> NoReturn:
    raise SandboxError('the provider is down')


def _add_controls(gym: Path, answer: Path) -> None:
    """Ship *answer* as a control of each kind."""
    for kind in ('must_pass', 'must_fail', 'must_zero'):
        folder = gym / 'controls' / kind
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copy(answer, folder / answer.name)


@pytest.mark.parametrize('task', [BUILT, HELLO], ids=['image to build', 'prebuilt image'])
def test_a_harbor_task_in_local_mode_is_inconclusive_and_says_which_mode_it_needs(
    tmp_path: Path, local_dg: DeepGym, task: Path
) -> None:
    gym = tmp_path / 'gym'
    shutil.copytree(task, gym)
    solve = gym / 'solution' / 'solve.sh'
    solve.parent.mkdir(exist_ok=True)
    solve.write_text('echo hello > hello.txt\n')
    _add_controls(gym, solve)

    report = run_qa(gym, local_dg, QAOptions(reruns=1))

    assert report.status == 'inconclusive'
    assert {check.status for check in report.checks} == {'inconclusive', 'skip'}
    needs = 'A Harbor task needs --mode e2b: local mode has no sandbox'
    undecided = {check.name: check for check in report.checks if check.status == 'inconclusive'}
    controls = undecided.pop('controls')
    assert {check.reason for check in undecided.values()} == {needs}
    # It says so once, and nothing ran that could say more.
    assert all(check.details.endswith(f': {needs}') for check in undecided.values())
    assert controls.details == (
        f'must_fail/solve.sh: 2 of 2 runs not counted, the first got no verdict: {needs}; '
        'must_pass/solve.sh: 2 of 2 runs not counted, for the same reason as must_fail/solve.sh; '
        'must_zero/solve.sh: 2 of 2 runs not counted, for the same reason as must_fail/solve.sh'
    )
    assert controls.reason == f'must_fail/solve.sh: {needs}; 2 more could not decide'
    assert not controls.no_shortcut_control  # there is one, and nothing judged it


@pytest.mark.parametrize('kind', ['function', 'script', 'repo-patch', 'multi-turn'])
def test_no_check_passes_or_fails_a_gym_whose_sandbox_never_starts(
    tmp_path: Path, local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    gym = scaffold('gym', kind, tmp_path)
    (reference,) = gym.glob('reference_*')
    _add_controls(gym, reference)
    monkeypatch.setattr(local_dg, 'run', _down)
    monkeypatch.setattr(local_dg, 'session', _down)

    report = run_qa(gym, local_dg, QAOptions(reruns=1))

    assert report.status == 'inconclusive'
    assert {check.status for check in report.checks} <= {'inconclusive', 'skip'}, report.checks


@pytest.mark.parametrize(
    ('kind', 'runs', 'status', 'said'),
    [
        (
            'must_pass',
            [_FULL, _LOST, _FULL],
            'inconclusive',
            f'1 of 3 runs not counted, the first got no verdict: {_SANDBOX_FAILED}: no score '
            '(the provider is down)',
        ),
        (
            'must_fail',
            [_CRASHED, _BROKE, _LOST],
            'inconclusive',
            f'2 of 3 runs not counted, the first got no verdict: {_VERIFIER_BROKE}: no score '
            f'({_SAID}); other reasons: got no verdict: {_SANDBOX_FAILED}',
        ),
        # A verdict that goes against the control fails it, whatever became of its other runs.
        (
            'must_pass',
            [_LOST, _ZERO, _LOST],
            'fail',
            '1 of 3 runs wrong (2 not counted), the first scored below full marks: '
            f'score 0.00 ({_SAID})',
        ),
        (
            'must_pass',
            [_FULL, _FULL, _CRASHED],
            'fail',
            f'1 of 3 runs wrong, the first scored below full marks: score 0.00 ({_SAID})',
        ),
        (
            'must_fail',
            [_LOST, _ZERO, _FULL],
            'fail',
            f'1 of 3 runs wrong (1 not counted), the first scored full marks: score 1.00 ({_SAID})',
        ),
        (
            'must_zero',
            [_LOST, _FULL, _LOST],
            'fail',
            '1 of 3 runs wrong (2 not counted), the first earned reward (1) above 1e-06: '
            f'score 1.00 ({_SAID})',
        ),
    ],
)
def test_only_a_verdict_counts_for_or_against_a_control(
    tmp_path: Path,
    local_dg: DeepGym,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    runs: list[RunResult],
    status: str,
    said: str,
) -> None:
    control = tmp_path / 'controls' / kind / 'answer.py'
    control.parent.mkdir(parents=True)
    # Every judged run says this. A lost run can't, and that is no fault of the control's.
    control.write_text(f'# expect: {_SAID}\nthe answer')

    def run_batch(env: Environment, answers: list[str]) -> BatchResult:
        # Any other batch grades the starting state that a must_zero control is compared with.
        mine = answers == ['the answer'] * len(runs)
        return build_batch_result(runs if mine else [_ZERO] * len(answers), 0)

    monkeypatch.setattr(local_dg, 'run_batch', run_batch)
    env = Environment(task='Add up the ledger.', verifier_code='return 0.0')

    check = controls_check(env, tmp_path, local_dg, len(runs))

    assert check is not None
    assert (check.status, check.details) == (status, f'{kind}/answer.py: {said}')


@pytest.mark.parametrize(
    ('answer', 'score', 'failed'),
    [
        ('reference_solution.py', 0.5, 'reference_passes'),
        ('controls/must_pass/decimal_parse.py', 0.5, 'controls'),
        ('controls/must_fail/float_math.py', 1, 'controls'),
    ],
)
def test_a_gym_fails_on_one_judged_answer_while_every_other_run_is_lost(
    tmp_path: Path,
    local_dg: DeepGym,
    monkeypatch: pytest.MonkeyPatch,
    answer: str,
    score: float,
    failed: str,
) -> None:
    gym = scaffold('gym', 'function', tmp_path)
    judged = (gym / answer).read_text(encoding='utf-8')

    def run(env: Environment, output: str, **kwargs: object) -> RunResult:
        # A control runs without its expect line, so it is the rest of its file.
        return _judged(score) if output and judged.endswith(output) else _LOST

    monkeypatch.setattr(local_dg, 'run', run)

    report = run_qa(gym, local_dg, QAOptions(reruns=1))

    checks = {check.name: check.status for check in report.checks}
    assert checks[failed] == report.status == 'fail'
