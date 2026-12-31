"""QA grades the wrong versions of a data answer: each of them must miss full marks."""

import json
from pathlib import Path
from typing import Any

import pytest

from deepgym.core import DeepGym
from deepgym.models import RunResult
from deepgym.qa import QAOptions, run_qa
from deepgym.qa.episode_mutants import replay_mutants

_WEAK = 'sorted(report) == sorted(want) and sum(report.values()) == sum(want.values())'
_SOUND = 'report == want'
_CRASHES = "report['A'] == want['A'] and report['B'] == want['B']"
_ALL_OR_NOTHING = 'float(passed)'
_EACH_ACCOUNT = 'sum(report.get(k) == v for k, v in want.items()) / len(want)'
_VERIFIER = """\
import json
import sys
from pathlib import Path
want = {{}}
for account, amount in json.loads(Path('ledger.json').read_text()):
    want[account] = want.get(account, 0) + amount
written = Path('report.json').read_text()
try:
    report = dict(json.loads(written))
except (TypeError, ValueError):
    report = {{}}
passed = {check}
case = dict(id='totals', passed=passed, actual_summary=written)
graded = dict(score={score}, passed=passed, cases=[case], error_type={error_type})
print(json.dumps(graded))
sys.exit(0 if passed else 1)
"""
_DONE = {'action_type': 'done'}
_SOURCE = 'Synthetic ledger regression fixture.'
_TOTALS = '{"A": 7, "B": 11}'
_PAIRS = '[["A", 7], ["B", 11]]'
_TOP = '{"A": 7, "B": 11, "top": "B"}'
# A file of a type QA does not know as data may be a program, so it is left alone.
_RST_NOTES = {'action_type': 'write_file', 'path': 'notes.rst', 'content': 'Totals: 18\n'}


def _write(report: str) -> list[dict[str, str]]:
    """Actions that deliver *report* with write_file."""
    return [{'action_type': 'write_file', 'path': 'report.json', 'content': report}, _DONE]


def _ledger(
    tmp_path: Path,
    check: str,
    reference: list[dict[str, str]],
    *,
    score: str = _ALL_OR_NOTHING,
    error_type: str = 'None',
) -> Path:
    """A data gym: total a ledger by account into report.json.

    *check* says when a report passes, *score* what it earns and *error_type* which error
    the verifier reports for it. Each is an expression in the verifier's own names.
    """
    gym = tmp_path / 'envs' / 'ledger'
    controls = gym / 'controls' / 'must_zero'
    controls.mkdir(parents=True)
    kinds = {action['action_type'] for action in reference} | {'write_file'}
    metadata = {'name': 'ledger', 'type': 'multi-turn', 'allowed_actions': sorted(kinds)}
    (gym / 'task.md').write_text('Sum the ledger amounts by account in report.json.')
    (gym / 'metadata.json').write_text(json.dumps(metadata))
    (gym / 'ledger.json').write_text('[["A", 3], ["B", 11], ["A", 4]]')
    (gym / 'report.json').write_text('{"A": 0, "B": 0}')
    (gym / 'reference_actions.json').write_text(json.dumps(reference))
    (controls / 'negative_totals.json').write_text(json.dumps(_write('{"A": -1, "B": -1}')))
    verifier = _VERIFIER.format(check=check, score=score, error_type=error_type)
    (gym / 'verifier.py').write_text(verifier)
    (tmp_path / 'SOURCE.md').write_text(_SOURCE)
    return gym


def _mutants_killed(gym: Path, dg: DeepGym) -> tuple[str, str]:
    """The status of QA with mutants on *gym*, and what its mutation check says."""
    report = run_qa(gym, dg, QAOptions(reruns=0, mutants=True))
    (mutants,) = (check for check in report.checks if check.name == 'mutants_killed')
    assert report.status == ('pass' if mutants.status == 'skip' else mutants.status)
    return mutants.status, mutants.details


def test_a_report_of_rows_gets_a_swap_that_keeps_the_total_too(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    status, details = _mutants_killed(_ledger(tmp_path, _WEAK, _write(_PAIRS)), local_dg)

    assert (status, details) == (
        'fail',
        '12/14 data mutants killed in local mode; verifier too weak, survived: '
        'report.json, swap [0][0] and [1][0]; report.json, swap [0][1] and [1][1]',
    )


@pytest.mark.parametrize(
    ('check', 'graded'),
    [
        # Half marks for one wrong account still miss full marks.
        (_SOUND, {'score': _EACH_ACCOUNT}),
        # A verifier that raises on a wrong report, or calls it the answer's error, has
        # refused it: that is a grade of 0.
        (_CRASHES, {}),
        (_SOUND, {'error_type': "'solution_error' if len(report) == 1 else None"}),
    ],
)
def test_a_mutant_is_killed_by_any_grade_below_full_marks(
    tmp_path: Path, local_dg: DeepGym, check: str, graded: dict[str, str]
) -> None:
    gym = _ledger(tmp_path, check, _write(_TOTALS), **graded)

    assert _mutants_killed(gym, local_dg) == ('pass', '5/5 data mutants killed in local mode')


def test_a_replay_that_got_no_verdict_proves_nothing(
    tmp_path: Path, local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    def replay_one_without_a_verdict(env: Any, plans: Any, dg: Any) -> list[tuple[Any, RunResult]]:
        played = list(replay_mutants(env, plans, dg))
        (lost,) = (at for at, plan in enumerate(plans) if '"A"' not in plan[0].content)
        trajectory, result = played[lost]
        played[lost] = trajectory, result.model_copy(update={'exit_code': 2})  # its sandbox failed
        return played

    monkeypatch.setattr('deepgym.qa.artifact_checks.replay_mutants', replay_one_without_a_verdict)

    status, details = _mutants_killed(_ledger(tmp_path, _SOUND, _write(_TOTALS)), local_dg)

    assert (status, details) == (
        'inconclusive',
        '4/5 data mutants killed in local mode; inconclusive: '
        'report.json, drop A (error_type=None, exit=2, truncated=False)',
    )


def test_a_mutant_that_lost_its_sandbox_is_no_kill(tmp_path: Path, local_dg: DeepGym) -> None:
    lost = "None if 'A' in report else 'policy_sandbox_failure'"
    gym = _ledger(tmp_path, _SOUND, _write(_TOTALS), error_type=lost)

    assert _mutants_killed(gym, local_dg) == (
        'inconclusive',
        '4/5 data mutants killed in local mode; inconclusive: '
        'report.json, drop A (error_type=policy_sandbox_failure, exit=1, truncated=False)',
    )


@pytest.mark.parametrize(
    ('check', 'outcome'),
    [
        ("report == {**want, 'top': 'B'}", ('pass', '8/8 data mutants killed in local mode')),
        # Any name is paid, so only a wrong name tells this verifier from the sound one.
        (
            "{k: report.get(k) for k in want} == want and bool(report.get('top'))",
            (
                'fail',
                '7/8 data mutants killed in local mode; verifier too weak, survived: '
                'report.json, top: each letter and digit replaced by the next',
            ),
        ),
    ],
)
def test_a_string_in_the_report_gets_a_wrong_value(
    tmp_path: Path, local_dg: DeepGym, check: str, outcome: tuple[str, str]
) -> None:
    assert _mutants_killed(_ledger(tmp_path, check, _write(_TOP)), local_dg) == outcome


def test_data_mutants_run_only_when_asked_for(tmp_path: Path, local_dg: DeepGym) -> None:
    report = run_qa(_ledger(tmp_path, _SOUND, _write(_TOTALS)), local_dg, QAOptions(reruns=0))

    assert report.passed and 'mutants_killed' not in [check.name for check in report.checks]


def test_a_file_qa_cannot_change_leaves_the_check_inconclusive(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    gym = _ledger(tmp_path, _SOUND, [_RST_NOTES, *_write(_TOTALS)])

    status, details = _mutants_killed(gym, local_dg)

    assert status == 'inconclusive'
    assert details.startswith(
        '5/5 data mutants killed in local mode; inconclusive: notes.rst holds no value'
    )


def test_no_changed_file_is_replayed_when_a_command_could_run_it(
    tmp_path: Path, local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    then_a_command = [*_write(_TOTALS)[:1], {'action_type': 'bash', 'content': 'true'}, _DONE]
    replayed: list[object] = []
    monkeypatch.setattr(
        'deepgym.qa.artifact_checks.replay_mutants', lambda *args: replayed.append(args)
    )

    result = _mutants_killed(_ledger(tmp_path, _SOUND, then_a_command), local_dg)

    assert result == (
        'skip',
        'QA can make no wrong version of what a bash action writes, and it replays no '
        'changed file that such an action could run',
    )
    assert not replayed


def test_each_file_the_reference_writes_gets_wrong_versions(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    notes = {'action_type': 'write_file', 'path': 'notes.txt', 'content': 'Total: 18\n'}
    gym = _ledger(tmp_path, _SOUND, [notes, *_write(_TOTALS)])

    status, details = _mutants_killed(gym, local_dg)

    # The verifier does not read the notes, so both wrong versions of them earn full marks.
    assert status == 'fail'
    assert details == (
        '5/7 data mutants killed in local mode; verifier too weak, survived: '
        'notes.txt, drop line 1; notes.txt, line 1 column 8: 18 -> 28'
    )


def test_the_check_says_of_how_many_wrong_versions_it_tried_a_sample(
    tmp_path: Path, local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr('deepgym.qa.artifact_mutants.MAX_MUTANTS', 6)
    gym = _ledger(tmp_path, _SOUND, _write(_PAIRS))

    assert _mutants_killed(gym, local_dg) == (
        'pass',
        '6/6 data mutants killed in local mode; a sample: 6 of the 14 wrong versions of '
        'report.json, with a share for each field and each kind of change, spread over the '
        'whole file',
    )


def test_a_reference_with_no_value_to_change_is_skipped_and_names_the_file(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    gym = _ledger(tmp_path, "report == {'answer': None}", _write('{"answer": null}'))

    status, details = _mutants_killed(gym, local_dg)

    assert status == 'skip'
    assert details.startswith(
        'QA can make no wrong version of what the reference writes; '
        'report.json holds no value QA can change'
    )


@pytest.mark.parametrize(
    ('check', 'error_type', 'reason'),
    [
        ('False', 'None', 'Reference did not solve'),
        # Full marks beside a sandbox failure are no grade.
        (_SOUND, "'sandbox_error' if passed else None", 'Reference got no verdict'),
    ],
)
def test_data_mutants_prove_nothing_when_the_reference_does_not_solve(
    tmp_path: Path, local_dg: DeepGym, check: str, error_type: str, reason: str
) -> None:
    unsolvable = _ledger(tmp_path, check, _write(_TOTALS), error_type=error_type)

    report = run_qa(unsolvable, local_dg, QAOptions(reruns=0, mutants=True))

    (mutants,) = (check for check in report.checks if check.name == 'mutants_killed')
    assert (mutants.status, mutants.details) == ('inconclusive', reason)


def test_a_mutant_scored_against_its_own_cases_fails_the_check(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    gym = _ledger(tmp_path, _SOUND, _write(_TOTALS))
    verifier = gym / 'verifier.py'
    # Its one case now passes for every report, also for one that scores 0.
    always = verifier.read_text().replace('passed=passed, actual', 'passed=True, actual')
    verifier.write_text(always)

    status, details = _mutants_killed(gym, local_dg)

    assert status == 'fail'
    assert details.startswith('0/5 data mutants killed in local mode; report.json, drop A: ')
