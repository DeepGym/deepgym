"""Which runs of a control count: a judged one always, a lost one never, and a run the verifier
itself broke only against a gym whose reference it judged every time and whose control never."""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

import pytest

from deepgym.core import DeepGym, build_batch_result
from deepgym.factory.scaffold import scaffold
from deepgym.models import Action, Environment, MultiTurnEnvironment, RunResult, Trajectory
from deepgym.qa import QAOptions, run_qa
from deepgym.qa.controls import controls_check
from deepgym.qa.outage import QAClient
from deepgym.qa.report import QACheck
from deepgym.registry import load_environment_dir
from tests.test_qa_no_verdict import _BROKE, _FULL, _LOST, _ZERO, _judged

_CRASH = _judged(0, 'runtime_error', exit_code=2)
_NO_MODULE = _judged(0, 'import_error', exit_code=2)
_SCORED_7 = _judged(0, 'invalid_score', exit_code=2)
_UNREADABLE = _judged(0, 'verifier_error')  # also a killed judge, or one whose output was lost
_TIMED_OUT = _judged(0, 'timeout')
_HALF = _ZERO.model_copy(update={'score': 0.5})
_ENV = Environment(task='Add up the ledger.', verifier_code='return 0.0')


def _control(gym: Path, kind: str, name: str, text: str) -> Path:
    """*gym* with this control alone."""
    shutil.rmtree(gym / 'controls', ignore_errors=True)
    path = gym / 'controls' / kind / name
    path.parent.mkdir(parents=True)
    path.write_text(text, encoding='utf-8')
    return gym


@pytest.mark.parametrize(('kind', 'judged'), [('must_pass', _FULL), ('must_fail', _ZERO)])
def test_a_lost_episode_of_a_control_is_not_dropped(
    tmp_path: Path, local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch, kind: str, judged: RunResult
) -> None:
    gym = scaffold('gym', 'multi-turn', tmp_path)
    _control(gym, kind, 'episode.json', (gym / 'reference_actions.json').read_text())
    replays = iter([judged, _LOST])
    monkeypatch.setattr(local_dg, 'run_episode', lambda *args: (Trajectory(), next(replays)))

    check = controls_check(load_environment_dir(gym), gym, QAClient(local_dg), runs=2)

    assert check is not None and check.status == 'inconclusive'
    assert check.details.startswith(f'{kind}/episode.json: 1 of 2 runs not counted')


@pytest.mark.parametrize('error', ['sandbox_error', 'timeout', 'incompatible_task'])
@pytest.mark.parametrize(('kind', 'judged'), [('must_pass', _FULL), ('must_fail', _ZERO)])
def test_a_score_without_a_verdict_is_never_taken_for_one(
    tmp_path: Path,
    local_dg: DeepGym,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    judged: RunResult,
    error: str,
) -> None:
    """A timeout of ours or a failed sandbox leaves whatever score the run had."""
    unjudged = judged.model_copy(update={'error_type': error})
    gym = _control(tmp_path, kind, 'answer.py', 'the answer')
    monkeypatch.setattr(
        local_dg, 'run_batch', lambda env, answers: build_batch_result([judged, unjudged], 0)
    )

    check = controls_check(_ENV, gym, local_dg, runs=2)

    assert check is not None and check.status == 'inconclusive'
    assert '1 of 2 runs not counted' in check.details


@pytest.mark.parametrize(
    ('usual', 'other', 'needs_zero', 'status', 'unsteady'),
    [
        (_ZERO, _FULL, False, 'fail', True),
        (_ZERO, _HALF, False, 'pass', True),
        (_ZERO, _HALF, True, 'inconclusive', True),
        (_ZERO, _ZERO.model_copy(update={'output': 'In other words.'}), False, 'fail', False),
        (_HALF, _LOST, False, 'inconclusive', False),
    ],
    ids=['full marks at times', 'some of them', 'no shortcut', 'another message', 'a lost run'],
)
def test_a_check_says_if_one_of_its_controls_did_not_always_score_the_same(
    usual: RunResult,
    other: RunResult,
    needs_zero: bool,
    status: str,
    unsteady: bool,
    tmp_path: Path,
    local_dg: DeepGym,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controls = tmp_path / 'controls' / 'must_fail'
    controls.mkdir(parents=True)
    for name in 'abc':
        (controls / name).write_text(f'# expect: {_ZERO.output}\n{name}')
    runs = [*[_ZERO] * 3, usual, other, usual, *[_ZERO] * 3]
    monkeypatch.setattr(local_dg, 'run_batch', lambda env, answers: build_batch_result(runs, 0))

    check = controls_check(_ENV, tmp_path, local_dg, runs=3, require_must_zero=needs_zero)

    assert (check.status, check.unsteady) == (status, unsteady)
    assert 'unsteady' not in check.model_dump()


def _must_fail(gym: Path, dg: DeepGym, *grades: RunResult) -> QACheck:
    """The check of must_fail controls a, b, c and so on, each graded once with its grade."""
    answers = dict(zip('abcdef', grades))
    for name in answers:
        path = gym / 'controls' / 'must_fail' / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
    dg.run = lambda env, answer, **kwargs: answers[answer]
    check = controls_check(_ENV, gym, dg, runs=1, reference_judged=True)
    assert check is not None
    return check


def test_controls_that_share_a_reason_give_it_once_and_each_is_named(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    check = _must_fail(tmp_path, local_dg, _LOST, _LOST, _TIMED_OUT, _LOST, _UNREADABLE)

    assert check.status == 'inconclusive'
    first, second, third, fourth, fifth = check.details.split('; must_fail/')
    assert first.startswith('must_fail/a: 1 of 1 runs not counted, the first got no verdict: ')
    assert 'The sandbox failed' in first and first.endswith('no score (the provider is down)')
    assert second == 'b: 1 of 1 runs not counted, for the same reason as must_fail/a'
    assert fourth == 'd: 1 of 1 runs not counted, for the same reason as must_fail/a'
    assert third.startswith('c: 1 of 1 runs not counted') and 'ran out of time' in third
    assert fifth.startswith('e: 1 of 1 runs not counted') and 'no valid verdict' in fifth


def test_controls_the_verifier_broke_on_each_keep_their_own_reason(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    check = _must_fail(tmp_path, local_dg, _CRASH, _CRASH)

    assert check.status == 'fail' and 'for the same reason' not in check.details
    assert check.details.count("The verifier's own code raised an error") == 2


@pytest.mark.parametrize('kind', ['must_pass', 'must_fail', 'must_zero'])
@pytest.mark.parametrize(
    ('references', 'runs', 'status'),
    [
        # The verifier judged the reference each time, so the environment works. The gym broke.
        ([_FULL, _FULL], [_CRASH, _CRASH], 'fail'),
        ([_ZERO, _FULL], [_NO_MODULE, _BROKE], 'fail'),
        ([_FULL, _FULL], [_SCORED_7, _SCORED_7], 'fail'),
        ([_FULL], [_CRASH], 'fail'),  # --reruns 0
        # One lost reference run is enough to doubt that it works for good.
        ([_FULL, _LOST], [_CRASH, _CRASH], 'inconclusive'),
        ([_LOST, _FULL], [_CRASH, _CRASH], 'inconclusive'),
        ([_FULL, _judged(0, 'solution_timeout')], [_CRASH, _CRASH], 'inconclusive'),
        # The control was judged once, or the machine may have ended a run.
        ([_FULL, _FULL], [_CRASH, 'judged'], 'inconclusive'),
        ([_FULL, _FULL], [_CRASH, _LOST], 'inconclusive'),
        ([_FULL, _FULL], [_TIMED_OUT, _TIMED_OUT], 'inconclusive'),
        ([_FULL, _FULL], [_UNREADABLE, _UNREADABLE], 'inconclusive'),
    ],
)
def test_a_control_the_verifier_breaks_on_every_time_fails_a_gym_that_works(
    tmp_path: Path,
    local_dg: DeepGym,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    references: list[RunResult],
    runs: list[RunResult | str],
    status: str,
) -> None:
    gym = _control(scaffold('gym', 'function', tmp_path), kind, 'odd.py', 'the odd answer')
    judged = _FULL if kind == 'must_pass' else _ZERO
    replays = iter([judged if run == 'judged' else run for run in runs])
    reference = iter(references)
    solution = (gym / 'reference_solution.py').read_text(encoding='utf-8')

    def run_batch(env: Environment, answers: list[str], **kwargs: object) -> object:
        grades = {'the odd answer': lambda: next(replays), solution: lambda: next(reference)}
        return build_batch_result([grades.get(a, lambda: _ZERO)() for a in answers], 0)

    monkeypatch.setattr(local_dg, 'run_batch', run_batch)

    report = run_qa(gym, local_dg, QAOptions(reruns=len(runs) - 1))

    (check,) = (check for check in report.checks if check.name == 'controls')
    assert check.status == status, check.details
    if status == 'fail':
        count = f'{len(runs)} of {len(runs)} runs wrong'
        said = f'{count}, the verifier judged the reference and broke on each: '
        assert check.details.startswith(f'{kind}/odd.py: {said}')


@pytest.mark.parametrize(('second', 'status'), [(_FULL, 'fail'), (_LOST, 'inconclusive')])
def test_an_episode_the_verifier_breaks_on_every_time_fails_a_gym_that_works(
    tmp_path: Path,
    local_dg: DeepGym,
    monkeypatch: pytest.MonkeyPatch,
    second: RunResult,
    status: str,
) -> None:
    odd = Action(action_type='bash', content='echo odd')
    gym = scaffold('gym', 'multi-turn', tmp_path)
    _control(gym, 'must_fail', 'odd.json', f'[{odd.model_dump_json()}]')
    references = iter([_FULL, second])

    def run_episode(
        env: MultiTurnEnvironment, agent: Callable[[object], Action]
    ) -> tuple[Trajectory, RunResult]:
        action = agent(None)
        if action == odd:
            return Trajectory(), _CRASH
        return Trajectory(), next(references) if action == env.reference_actions[0] else _ZERO

    monkeypatch.setattr(local_dg, 'run_episode', run_episode)

    report = run_qa(gym, local_dg, QAOptions(reruns=1))

    (check,) = (check for check in report.checks if check.name == 'controls')
    assert check.status == status, check.details


def test_without_a_reference_nothing_shows_that_the_gym_works(
    tmp_path: Path, local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    gym = _control(scaffold('gym', 'function', tmp_path), 'must_fail', 'odd.py', 'the odd answer')
    (gym / 'reference_solution.py').unlink()

    def run_batch(env: Environment, answers: list[str], **kwargs: object) -> object:
        return build_batch_result([_CRASH if a == 'the odd answer' else _ZERO for a in answers], 0)

    monkeypatch.setattr(local_dg, 'run_batch', run_batch)

    report = run_qa(gym, local_dg, QAOptions(reruns=1))

    checks = {check.name: check.status for check in report.checks}
    assert (checks['reference_passes'], checks['controls']) == ('fail', 'inconclusive')
