"""A single-turn answer that is JSON is mutated as data, by the check that mutates code."""

from pathlib import Path

import pytest

from deepgym.core import DeepGym
from deepgym.models import Environment
from deepgym.qa.artifact_mutants import artifact_mutants
from deepgym.qa.equivalent import HOW_TO_MARK
from deepgym.qa.gate import reference_mutation_check
from deepgym.registry import load_environment_dir
from tests.test_qa_artifact_checks import (
    _ALL_OR_NOTHING,
    _CRASHES,
    _EACH_ACCOUNT,
    _SOUND,
    _TOTALS,
    _WEAK,
)
from tests.test_qa_mutants import needs_sandbox

_VERIFIER = """\
import json

def verify(solution_path, test_cases_path=None):
    try:
        report = json.loads(open(solution_path, encoding='utf-8').read())
    except ValueError:
        report = None
    want = {{'A': 7, 'B': 11}}
    passed = isinstance(report, dict) and {check}
    case = {{'id': 'totals', 'passed': passed, 'actual_summary': json.dumps(report)}}
    return {{'score': {score}, 'passed': passed, 'cases': [case]}}
"""


# The plainest partial credit: the share of the right values and no more. The runtime marks
# such a score as passed from a half up, so a report with one wrong value of two passes.
_BARE_SHARE = f"""\
import json

def verify(solution_path, test_cases_path=None):
    report = json.loads(open(solution_path, encoding='utf-8').read())
    want = {{'A': 7, 'B': 11}}
    return {_EACH_ACCOUNT}
"""


(_SWAP,) = [m for m in artifact_mutants(_TOTALS).mutants if m.description == 'swap A and B']


def _grades(check: str, score: str = _ALL_OR_NOTHING) -> str:
    """A verifier that passes a report on *check* and pays it *score*."""
    return _VERIFIER.format(check=check, score=score)


def _answer_gym(gym: Path, answer: str, verifier: str) -> Environment:
    """A single-turn gym in the folder *gym* whose reference answer is the JSON *answer*."""
    controls = gym / 'controls' / 'must_zero'
    controls.mkdir(parents=True)
    (gym / 'task.md').write_text('Total the ledger by account, as JSON.')
    (gym / 'metadata.json').write_text('{"name": "ledger_answer"}')
    (gym / 'verifier.py').write_text(verifier)
    (gym / 'reference_solution.py').write_text(answer)
    (controls / 'negative_totals.py').write_text('{"A": -1, "B": -1}')
    env = load_environment_dir(gym)
    assert isinstance(env, Environment)
    return env


@needs_sandbox
@pytest.mark.parametrize(
    ('verifier', 'status', 'details'),
    [
        (_grades(_SOUND), 'pass', 'mutation score 5/5 (100%) of 5 mutants in local mode'),
        # Half marks for one wrong account still miss full marks.
        (
            _grades(_SOUND, _EACH_ACCOUNT),
            'pass',
            'mutation score 5/5 (100%) of 5 mutants in local mode',
        ),
        # And they miss them when the verifier marks half marks as passed.
        (_BARE_SHARE, 'pass', 'mutation score 5/5 (100%) of 5 mutants in local mode'),
        (
            _grades(_WEAK),
            'fail',
            f'mutation score 4/5 (80%) of 5 mutants in local mode; survived: {_SWAP.label}; '
            f'{HOW_TO_MARK}',
        ),
        # A verifier that raises on a wrong answer has refused it: that is a grade of 0.
        (_grades(_CRASHES), 'pass', 'mutation score 5/5 (100%) of 5 mutants in local mode'),
    ],
    ids=['sound', 'each-account', 'bare-share', 'weak', 'raises'],
)
def test_a_json_answer_is_graded_in_the_words_of_code_mutants_on_full_marks_alone(
    tmp_path: Path, local_dg: DeepGym, verifier: str, status: str, details: str
) -> None:
    env = _answer_gym(tmp_path / 'gym', _TOTALS, verifier)

    mutants = reference_mutation_check(env, local_dg)

    assert (mutants.status, mutants.details) == (status, details)


@needs_sandbox
def test_the_check_says_of_how_many_wrong_versions_it_tried_a_sample(
    tmp_path: Path, local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr('deepgym.qa.artifact_mutants.MAX_MUTANTS', 4)
    env = _answer_gym(tmp_path / 'gym', _TOTALS, _grades(_SOUND))

    mutants = reference_mutation_check(env, local_dg)

    assert (mutants.status, mutants.details) == (
        'pass',
        'mutation score 4/4 (100%) of 4 mutants in local mode; a sample: 4 of the 5 wrong '
        'versions of the answer, with a share for each field and each kind of change, spread '
        'over the whole file',
    )


def test_an_answer_with_no_value_to_change_has_no_wrong_version_to_grade(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    env = _answer_gym(tmp_path / 'gym', '{"answer": null}', _grades("report == {'answer': None}"))

    mutants = reference_mutation_check(env, local_dg)

    assert mutants.status == 'skip'
    assert mutants.details == 'reference is not Python code or has nothing to mutate'
