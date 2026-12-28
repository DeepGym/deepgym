"""The short reason of an undecided check: why, without what its runs printed, which the check's
details hold. A list shows it on one line."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from deepgym.core import DeepGym, build_batch_result
from deepgym.exceptions import IncompatibleTaskError
from deepgym.factory.scaffold import scaffold
from deepgym.models import BatchResult, Environment, RunResult
from deepgym.qa.checks import earns_nothing, episode, hack_resistant, run_verdicts
from deepgym.qa.controls import controls_check
from deepgym.qa.mutants import mutation_check
from deepgym.qa.report import QACheck
from deepgym.qa.unchanged import unchanged_fails
from deepgym.registry import load_environment_dir
from deepgym.sandbox import error_result
from tests.test_qa_no_verdict import _FULL, _LOST, _SANDBOX_FAILED, _VERIFIER_BROKE, _ZERO

_ENV = Environment(task='Add up the ledger.', verifier_code='return 0.0')
_PRINTED = '\n'.join(f'row {row}: no rate for this day' for row in range(400))
_BROKE = _ZERO.model_copy(update={'exit_code': 2, 'output': _PRINTED})


def test_the_reason_leaves_out_what_the_verifier_printed_and_the_details_keep_it() -> None:
    reference, deterministic, empty = run_verdicts([_BROKE, _BROKE, _BROKE], runs=2)

    assert reference.reason == deterministic.reason == empty.reason == _VERIFIER_BROKE
    for check, run in ((reference, 'the reference'), (empty, 'the run')):
        assert check.details == f'{run} got no verdict: {_VERIFIER_BROKE}: no score ({_PRINTED})'


def test_the_attacks_reason_counts_them_and_says_why(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(local_dg, 'run', lambda env, attack, **kwargs: _BROKE)

    check = hack_resistant(_ENV, local_dg)

    counted = '5 of 5 attacks got no verdict'
    assert (check.status, check.reason) == ('inconclusive', f'{counted}: {_VERIFIER_BROKE}')
    assert check.details.startswith(f'{counted}: empty (') and _PRINTED in check.details


def test_the_mutants_reason_is_that_the_reference_needs_more_than_a_confined_run(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr('deepgym.qa.mutants.mutation_runner', lambda dg, name: dg)
    monkeypatch.setattr(local_dg, 'run', lambda env, answer, **kwargs: _BROKE)

    check = mutation_check(_ENV, 'def f(x):\n    return x + 1\n', local_dg)

    assert (check.status, check.reason) == (
        'inconclusive',
        'the reference does not score full marks in a confined run (verifier_error)',
    )
    assert check.details.startswith(f'{check.reason}: ') and _PRINTED in check.details


def test_the_reason_of_a_diff_that_changes_nothing_is_that_of_its_run(
    tmp_path: Path, local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = load_environment_dir(scaffold('gym', 'repo-patch', tmp_path))
    runs = [_ZERO, _BROKE]
    monkeypatch.setattr(local_dg, 'run_batch', lambda env, diffs: build_batch_result(runs, 0))

    check = unchanged_fails(env, env.reference_solution, local_dg)

    assert (check.status, check.reason, check.score) == ('inconclusive', _VERIFIER_BROKE, None)
    assert 'a diff that changes no bytes: score 0.00' in check.details
    assert _PRINTED in check.details


def test_an_unexpected_error_gives_its_own_first_line(tmp_path: Path, local_dg: DeepGym) -> None:
    asked = 'API key is required, please visit the dashboard.\nYou can set `E2B_API_KEY`.'
    lost = error_result(RuntimeError(asked))

    reference, deterministic, empty = run_verdicts([lost, lost, lost], runs=2)

    said = 'Unexpected error: API key is required, please visit the dashboard.'
    assert {check.reason for check in (reference, deterministic, empty)} == {said}
    assert asked in reference.details and asked in empty.details
    unknown = 'a reference run got no verdict, so this is unknown'
    assert deterministic.details == f'{unknown}: {said}'
    assert _graded(tmp_path, local_dg, {'must_fail/a': lost}).reason == f'must_fail/a: {said}'
    # One that says nothing leaves the glossary's words.
    mute = earns_nothing('empty_fails', error_result(RuntimeError()))
    assert mute.reason == 'An unexpected error stopped the grading'


def test_a_run_that_was_refused_says_what_it_needs_and_no_more(
    tmp_path: Path, local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(env: Environment) -> None:
        raise IncompatibleTaskError('E2B needs a linux/amd64 image')

    monkeypatch.setattr(local_dg, 'session', refuse)
    env = load_environment_dir(scaffold('gym', 'multi-turn', tmp_path))

    check = earns_nothing('empty_fails', episode(env, [], local_dg))

    assert (check.status, check.reason) == ('inconclusive', 'E2B needs a linux/amd64 image')
    assert check.details == 'the run got no verdict: E2B needs a linux/amd64 image'


def test_a_check_that_decided_has_no_reason(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    judged = run_verdicts([_FULL, _FULL, _ZERO], runs=2) + run_verdicts([_ZERO, _FULL, _FULL], 2)
    monkeypatch.setattr(local_dg, 'run', lambda env, attack, **kwargs: _ZERO)
    judged += [earns_nothing('empty_fails', _FULL), hack_resistant(_ENV, local_dg)]

    assert {check.status for check in judged} == {'pass', 'fail'}
    assert {check.reason for check in judged} == {None}


def _graded(gym: Path, dg: DeepGym, controls: dict[str, RunResult]) -> QACheck:
    """The check of *controls*, by their paths under controls/, each run once with its grade."""
    for path in controls:
        file = gym / 'controls' / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(path)

    def run_batch(env: Environment, answers: list[str]) -> BatchResult:
        # Any other answer is the starting state that a must_zero control is compared with.
        return build_batch_result([controls.get(answer, _ZERO) for answer in answers], 0)

    dg.run_batch = run_batch
    check = controls_check(_ENV, gym, dg, runs=1)
    assert check is not None
    return check


def test_controls_of_every_kind_share_a_reason(tmp_path: Path, local_dg: DeepGym) -> None:
    lost = dict.fromkeys(('must_fail/a', 'must_pass/b', 'must_zero/c', 'must_zero/d'), _LOST)

    check = _graded(tmp_path, local_dg, lost)

    first, *others = check.details.split('; ')
    assert first == (
        f'must_fail/a: 1 of 1 runs not counted, the first got no verdict: {_SANDBOX_FAILED}: '
        'no score (the provider is down)'
    )
    same = '1 of 1 runs not counted, for the same reason as must_fail/a'
    assert others == [f'must_pass/b: {same}', f'must_zero/c: {same}', f'must_zero/d: {same}']
    assert check.reason == 'must_fail/a: the provider is down; 3 more could not decide'


def test_the_controls_reason_gives_no_control_the_cause_of_another(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    check = _graded(tmp_path, local_dg, {'must_fail/a': _LOST, 'must_pass/b': _BROKE})

    assert check.reason == 'must_fail/a: the provider is down; 1 more could not decide'
    assert f'must_pass/b: 1 of 1 runs not counted, the first got no verdict: {_VERIFIER_BROKE}' in (
        check.details
    )


def test_a_controls_reason_is_that_of_its_first_run_that_did_not_count(
    tmp_path: Path, local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    control = tmp_path / 'controls' / 'must_fail' / 'a'
    control.parent.mkdir(parents=True)
    control.write_text('an answer')
    runs = [_ZERO, _LOST, _BROKE]
    monkeypatch.setattr(local_dg, 'run_batch', lambda env, answers: build_batch_result(runs, 0))

    check = controls_check(_ENV, tmp_path, local_dg, runs=3)

    assert check is not None and check.reason == 'must_fail/a: the provider is down'
    assert check.details.startswith(
        'must_fail/a: 2 of 3 runs not counted, the first got no verdict'
    )
    assert check.details.endswith(f'other reasons: got no verdict: {_VERIFIER_BROKE}')


def test_one_traceback_from_two_local_runs_is_one_reason(tmp_path: Path, local_dg: DeepGym) -> None:
    def raised(folder: str, line: int) -> RunResult:
        trace = f'File "/tmp/deepgym_runs_x7/{folder}/judge/verifier.py", line {line}, in verify'
        return _BROKE.model_copy(update={'output': trace})

    check = _graded(
        tmp_path,
        local_dg,
        {
            'must_fail/a': raised('tmp1_a', 20),
            'must_fail/b': raised('tmpq9', 20),
            'must_fail/c': raised('tmpq9', 21),
        },
    )

    first, second, third = check.details.split('; ')
    assert '/tmp1_a/judge/verifier.py", line 20' in first
    assert second == 'must_fail/b: 1 of 1 runs not counted, for the same reason as must_fail/a'
    assert '/tmpq9/judge/verifier.py", line 21' in third


def test_the_controls_reason_names_the_first_that_could_not_decide(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    shows_nothing = _graded(tmp_path / 'one', local_dg, {'must_zero/idle': _ZERO})
    assert shows_nothing.status == 'inconclusive'
    assert shows_nothing.reason == (
        'must_zero/idle: no shortcut check: no graded outcome differs from the starting state'
    )

    # One that was judged is not among them, and a gym that failed has no open question.
    judged = {'must_fail/a': _ZERO, 'must_pass/b': _BROKE}
    assert _graded(tmp_path / 'two', local_dg, judged).reason == f'must_pass/b: {_VERIFIER_BROKE}'
    failed = _graded(tmp_path / 'three', local_dg, {'must_fail/a': _FULL, 'must_pass/b': _LOST})
    assert (failed.status, failed.reason) == ('fail', None)


def test_a_report_from_before_the_reason_still_loads() -> None:
    check = {'name': 'empty_fails', 'status': 'inconclusive', 'details': 'the run got no verdict'}

    assert QACheck.model_validate_json(json.dumps(check)).reason is None
