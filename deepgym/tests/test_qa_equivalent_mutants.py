"""Equivalent mutants: marked by id beside the verifier, they count neither way."""

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from deepgym.core import DeepGym
from deepgym.models import Environment
from deepgym.qa.artifact_mutants import json_mutants
from deepgym.qa.mutants import Mutant, mutants, mutation_check
from deepgym.qa.patch_mutants import patch_mutants
from deepgym.registry import environment_dir, load_environment, load_environment_dir
from tests.conftest import ENVS_DIR
from tests.test_qa_mutants import needs_sandbox

_REFERENCE = 'def f(x):\n    return x + 1\n'
_PAYS_ANYTHING = 'def verify(solution_path, test_cases_path=None):\n    return 1.0\n'
_STRONG = (
    'from deepgym_solution import load_solution\n\n'
    'def verify(solution_path, test_cases_path=None):\n'
    '    f = load_solution(solution_path).f\n'
    '    return float(f(1) == 2 and f(5) == 6)\n'
)
_NOT_NONE = (
    'from deepgym_solution import load_solution\n\n'
    'def verify(solution_path, test_cases_path=None):\n'
    '    return float(load_solution(solution_path).f(1) is not None)\n'
)
_SHOWS_WHAT_IT_GOT = (
    'from deepgym_solution import load_solution\n\n'
    'def verify(solution_path, test_cases_path=None):\n'
    '    got = load_solution(solution_path).f(1)\n'
    "    case = {'id': '1', 'passed': got is not None, 'actual_summary': repr(got)}\n"
    "    return {'score': float(got is not None), 'passed': got is not None, 'cases': [case]}\n"
)


def _marked_env(folder: Path, verifier: str, marks: object) -> Environment:
    """An env whose verifier is in *folder*, with *marks* beside it as the marks file: as
    JSON, or as it is if it is text."""
    (folder / 'verifier.py').write_text(verifier, encoding='utf-8')
    text = marks if isinstance(marks, str) else json.dumps(marks)
    (folder / 'equivalent_mutants.json').write_text(text, encoding='utf-8')
    return Environment(task='t', verifier_path=folder / 'verifier.py')


def _excused(*reasons: tuple[Mutant, str]) -> str:
    """What the report says of marks that hold."""
    return (
        f"{len(reasons)} more are marked as behaving like the reference, so they don't count. "
        'Reasons from `equivalent_mutants.json`:'
        + ''.join(f'\n  - {mutant.label}: {reason}' for mutant, reason in reasons)
    )


def _named(*descriptions: str) -> list[Mutant]:
    """The mutants of the reference with these *descriptions*, in their order."""
    found = {mutant.description: mutant for mutant in mutants(_REFERENCE)}
    return [found[description] for description in descriptions]


def test_edits_of_one_line_that_read_alike_are_named_by_line_and_column() -> None:
    found = {m.description: m.source for m in mutants('def f(n):\n    return range(1, n + 1)\n')}
    chained = [m.description for m in mutants('def f(n):\n    return (0\n    < n\n    < 9)\n')]

    assert 'range(0, n + 1)' in found['line 2 column 18: off-by-one 1 -> 0']
    assert 'range(1, n + 0)' in found['line 2 column 25: off-by-one 1 -> 0']
    assert 'line 2: dropped `return range(1, n + 1)`' in found  # the only one of its kind
    # Each place is where the edit first differs from the reference, not the expression's line.
    assert {'line 3 column 6: < -> <=', 'line 4 column 6: < -> <='} <= set(chained)
    assert len(set(chained)) == len(chained)


def test_each_mutant_is_labeled_with_an_id_of_its_own() -> None:
    found = mutants(_REFERENCE)

    for mutant in found:
        assert mutant.label == f'{mutant.description} [{mutant.id}]'
    assert len({mutant.id for mutant in found}) == len(found) == 4


def test_an_edit_inside_a_dropped_statement_renames_that_mutant() -> None:
    # Dropping v1's copy of the list is equivalent. v2 edits only that line to keep the
    # positive values: dropping it is now a bug with the same code, and v1's mark must go.
    v1 = 'def total(xs: list) -> int:\n    xs = [x for x in xs]\n    return sum(xs)\n'
    v2 = v1.replace('in xs]', 'in xs if x > 0]')
    (copy,) = [m for m in mutants(v1) if m.description.startswith('line 2: dropped')]
    (positives,) = [m for m in mutants(v2) if m.description.startswith('line 2: dropped')]

    assert copy.source == positives.source
    assert copy.id != positives.id


def test_an_edit_of_a_dropped_value_renames_that_data_mutant() -> None:
    (seven,) = [m for m in json_mutants('{"A": 7, "B": 11}') or () if m.description == 'drop A']
    (eight,) = [m for m in json_mutants('{"A": 8, "B": 11}') or () if m.description == 'drop A']

    assert seven.source == eight.source == '{"B": 11}'
    assert seven.id != eight.id


def _marked(folder: Path) -> dict[str, str | None]:
    """Each mark in *folder*, in its order, with the description of the mutant of the
    reference beside it that it names: None for a mark that names none."""
    marks = json.loads((folder / 'equivalent_mutants.json').read_text(encoding='utf-8'))
    env = load_environment_dir(folder)
    patched = env.reference_solution_path.suffix == '.diff'
    reference = env.reference_solution or ''
    found = patch_mutants(reference, env.patch_files).mutants if patched else mutants(reference)
    named = {mutant.id: mutant.description for mutant in found}
    return {key: named.get(key) for key in marks}


def test_coin_change_marks_four_of_its_mutants_by_id() -> None:
    folder = environment_dir('coin_change')
    assert folder is not None

    assert list(_marked(folder).values()) == [
        'line 2: off-by-one 1 -> 2',  # dp = [...] * (amount + 2)
        'line 4 column 20: off-by-one 1 -> 0',  # range(0, amount + 1)
        'line 6: < -> <=',
        'line 6: off-by-one 1 -> 0',  # dp[i - c] + 0 < dp[i]
    ]


@pytest.mark.parametrize(
    'folder',
    sorted(path.parent for path in ENVS_DIR.rglob('equivalent_mutants.json')),
    ids=lambda folder: folder.relative_to(ENVS_DIR).as_posix(),
)
def test_every_mark_of_a_built_in_env_names_one_of_its_mutants(folder: Path) -> None:
    # An edit of the reference renames every mutant: its marks must be made again.
    assert [key for key, description in _marked(folder).items() if description is None] == []


_SHAPE = 'must be a JSON object that gives each mutant id a one-line reason'


@pytest.mark.parametrize(
    ('marks', 'problem'),
    [
        (['655c94e0c9a2'], _SHAPE),
        ({'655c94e0c9a2': ''}, _SHAPE),
        ({'655c94e0c9a2': 'one\ntwo'}, _SHAPE),
        ({'655c94e0c9a2': 7}, _SHAPE),
        ('{"655c94e0c9a2": ', 'Expecting value: line 1 column 18 (char 17)'),
    ],
    ids=['list', 'no-reason', 'two-lines', 'number', 'not-json'],
)
def test_a_broken_marks_file_fails_the_check_before_any_mutant_runs(
    tmp_path: Path, marks: object, problem: str
) -> None:
    env = _marked_env(tmp_path, _STRONG, marks)
    dg = MagicMock(spec=DeepGym)

    check = mutation_check(env, _REFERENCE, dg)

    assert (check.status, check.details) == ('fail', f'equivalent_mutants.json: {problem}')
    dg.run_batch.assert_not_called()


@needs_sandbox
def test_marked_survivors_are_listed_with_their_reasons_and_count_neither_way(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    dropped, constant, up, down = _named(
        'line 2: dropped `return x + 1`',
        'line 2: return x + 1 -> None',
        'line 2: off-by-one 1 -> 2',
        'line 2: off-by-one 1 -> 0',
    )
    marks = {up.id: 'reason one', down.id: 'reason two'}
    env = _marked_env(tmp_path, _PAYS_ANYTHING, marks)

    check = mutation_check(env, _REFERENCE, local_dg)

    assert (check.status, check.details) == (
        'fail',
        'mutation score 0/2 (0%) of 4 mutants in local mode; survived: '
        f'{dropped.label}; {constant.label}; if one behaves like the reference, put its id in '
        '`equivalent_mutants.json` with the reason; '
        + _excused((up, 'reason one'), (down, 'reason two')),
    )


@needs_sandbox
def test_with_every_judged_mutant_marked_nothing_tested_the_verifier(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    found = mutants(_REFERENCE)
    env = _marked_env(tmp_path, _PAYS_ANYTHING, {m.id: 'same' for m in found})

    check = mutation_check(env, _REFERENCE, local_dg)

    assert (check.status, check.details) == (
        'inconclusive',
        'mutation score 0/0 of 4 mutants in local mode; ' + _excused(*((m, 'same') for m in found)),
    )


@needs_sandbox
def test_a_marked_mutant_is_named_if_a_case_shows_another_result(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    up, down = _named('line 2: off-by-one 1 -> 2', 'line 2: off-by-one 1 -> 0')
    env = _marked_env(tmp_path, _SHOWS_WHAT_IT_GOT, {up.id: 'same', down.id: 'same'})

    check = mutation_check(env, _REFERENCE, local_dg)

    assert (check.status, check.details) == (
        'pass',
        'mutation score 2/2 (100%) of 4 mutants in local mode; '
        'marked, though a case shows another result than for the reference, or its cases cannot '
        f'be compared: {up.label}; {down.label}; ' + _excused((up, 'same'), (down, 'same')),
    )


@needs_sandbox
def test_no_marked_mutant_is_named_where_each_run_has_inputs_of_its_own(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    # The cases of two runs then say nothing about how the two answers compare.
    marks = {mutant.id: 'same' for mutant in _named('line 2: off-by-one 1 -> 2')}
    verifier = (
        'import os\n\n'
        'from deepgym_solution import load_solution\n\n'
        'def verify(solution_path, test_cases_path=None):\n'
        "    seed = int.from_bytes(os.urandom(6), 'big')\n"
        '    got = load_solution(solution_path).f(seed)\n'
        '    right = got is not None and got > seed\n'
        "    case = {'id': str(seed), 'passed': right, 'actual_summary': repr(got)}\n"
        "    return {'score': float(right), 'passed': right, 'cases': [case], 'seed': seed}\n"
    )

    check = mutation_check(_marked_env(tmp_path, verifier, marks), _REFERENCE, local_dg)

    assert check.status == 'pass', check.details
    assert 'though a case shows another result' not in check.details


@needs_sandbox
def test_a_mark_on_a_killed_mutant_or_on_no_mutant_is_stale(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    (up,) = _named('line 2: off-by-one 1 -> 2')
    env = _marked_env(tmp_path, _STRONG, {up.id: 'wrong', '000000000000': 'gone'})

    check = mutation_check(env, _REFERENCE, local_dg)

    assert (check.status, check.details) == (
        'pass',
        'mutation score 4/4 (100%) of 4 mutants in local mode; '
        f'stale marks in `equivalent_mutants.json`: {up.label} (killed); '
        '000000000000 (not among these mutants)',
    )


@needs_sandbox
def test_an_edit_of_the_verifier_alone_keeps_every_mark(tmp_path: Path, local_dg: DeepGym) -> None:
    up, down = _named('line 2: off-by-one 1 -> 2', 'line 2: off-by-one 1 -> 0')
    marks = {up.id: 'reason one', down.id: 'reason two'}
    marked = _excused((up, 'reason one'), (down, 'reason two'))
    weak = mutation_check(_marked_env(tmp_path, _PAYS_ANYTHING, marks), _REFERENCE, local_dg)

    # Only the verifier changes: it now kills the two mutants that return None.
    stronger = mutation_check(_marked_env(tmp_path, _NOT_NONE, marks), _REFERENCE, local_dg)

    assert weak.details.endswith(marked)
    assert (stronger.status, stronger.details) == (
        'pass',
        f'mutation score 2/2 (100%) of 4 mutants in local mode; {marked}',
    )


@needs_sandbox
def test_shipped_coin_change_passes_its_mutation_check(local_dg: DeepGym) -> None:
    env = load_environment('coin_change')
    assert env.reference_solution is not None

    check = mutation_check(env, env.reference_solution, local_dg)

    assert check.status == 'pass', check.details
    assert check.details.startswith(
        'mutation score 24/24 (100%) of 28 mutants in local mode; 4 more are marked as behaving '
        "like the reference, so they don't count. Reasons from `equivalent_mutants.json`:\n"
        '  - line 2: off-by-one 1 -> 2 [414f8fdb754a]: dp = [...] * (amount + 2) adds a slot'
    )
    assert 'stale' not in check.details
