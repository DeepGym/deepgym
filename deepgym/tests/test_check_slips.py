"""``deepgym check`` names slips of a first gym that every other check passes."""

from pathlib import Path
from unittest.mock import Mock

import pytest

from deepgym.core import DeepGym
from deepgym.exceptions import SandboxError
from deepgym.factory.check import check_env, lint_env
from deepgym.factory.scaffold import KINDS, Kind, scaffold
from deepgym.factory.slips import slips
from deepgym.harbor import export_environment
from deepgym.qa.report import QACheck
from deepgym.registry import load_environment_dir
from deepgym.sandbox import error_result
from tests.test_factory import _cli, _statuses
from tests.test_qa_mutants import needs_sandbox

_VERIFY = (
    'from deepgym_solution import load_solution\n\n\ndef verify(path):\n'
    '    sol = load_solution(path)\n'
)
_TEXT = (
    'from deepgym_solution import solution_source\n\n\ndef verify(path):\n'
    '    text = solution_source(path)\n    return {}\n'
)
_ROWS = '    rows = [3, 1, 2]\n    got = sol.ordered(rows)\n'
_REFERENCE = 'def ordered(rows):\n    return sorted(rows)\n'
_TASK = 'Write a Python function `ordered(rows)` that returns the rows, the smallest first.\n'


def _gym(parent: Path, verifier: str, task: str = _TASK, reference: str = _REFERENCE) -> Path:
    folder = parent / 'my_gym'
    folder.mkdir(parents=True)
    (folder / 'task.md').write_text(task)
    (folder / 'verifier.py').write_text(verifier)
    (folder / 'reference_solution.py').write_text(reference)
    (folder / 'metadata.json').write_text('{"name": "my_gym"}')
    return folder


@needs_sandbox
def test_a_slip_is_a_warning_and_nothing_keeps_it(
    tmp_path: Path, registry_cache: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    task = 'Write a Python function that returns the rows reordered, the smallest first.\n'
    verdict = (
        "    case = {'id': 'three', 'passed': got == [1, 2, 3], 'error': f'got {got}'}\n"
        "    return {'score': float(case['passed']), 'passed': case['passed'], 'cases': [case]}\n"
    )
    gym = _gym(tmp_path, _VERIFY + _ROWS + verdict, task)

    assert _cli('check', str(gym)) == 0

    _, _, shown = capsys.readouterr().out.partition('result: PASS\n')
    assert shown == (
        '\nwarnings (none changes the result)\n'
        '  warning: task.md: never names what verifier.py calls (ordered); a right answer can call '
        'it anything, so name it in the task\n'
    )
    assert lint_env(gym) == []  # what an approval keeps

    folders = [str(gym), str(scaffold('new_gym', 'function', tmp_path))]
    assert _cli('register', '--as', 'mine', *folders) == 0
    capsys.readouterr()
    assert _cli('check', 'mine') == 0

    rows = capsys.readouterr().out.splitlines()[:2]
    assert [row.endswith(' (warnings: 1)') for row in rows] == [True, False]


@pytest.mark.parametrize(
    'loop',
    [
        '    for rows, want in CASES:\n'
        '        if sol.ordered(rows) != want:\n            return 0.0\n        return 1.0\n',
        '    for rows, want in [([], []), ([1], [1])]:\n'
        '        if sol.ordered(rows) == want:\n            return 1.0\n'
        '        else:\n            return 0.0\n',
        '    for name, rows in enumerate(sorted(CASES.values())):\n'
        '        try:\n            assert sol.ordered(rows)[0] == name\n            return 1.0\n'
        '        except Exception:\n            return 0.0\n',
    ],
)
def test_a_loop_over_the_cases_that_ends_with_the_first(
    loop: str, tmp_path: Path, local_dg: DeepGym
) -> None:
    gym = _gym(tmp_path, _VERIFY + loop)

    assert slips(gym, [], local_dg) == [
        'verifier.py:6: this loop returns in its first round, so only the first case counts; '
        'put the return behind the loop'
    ]


def test_the_verifiers_own_list_compared_after_the_answer_got_a_copy(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    gym = _gym(tmp_path, f'{_VERIFY}{_ROWS}    return float(rows == [3, 1, 2])\n')

    assert slips(gym, [], local_dg) == [
        "verifier.py:8: rows is the verifier's own, and the answer got a copy, so this never shows "
        'what the answer did to it; let a driver beside the answer (load_files) return it, and '
        'compare that'
    ]


@pytest.mark.parametrize(('status', 'found'), [('fail', 1), ('pass', 0)])
def test_a_change_that_is_expected_is_named_only_if_the_reference_fails(
    status: str, found: int, tmp_path: Path, local_dg: DeepGym
) -> None:
    body = '    rows = [2, 1]\n    sol.ordered(rows)\n    return float(rows == [1, 2])\n'
    check = QACheck(name='reference_passes', status=status, details='')

    assert len(slips(_gym(tmp_path, _VERIFY + body), [check], local_dg)) == found


_OVER_CASES = '    for case in cases:\n        return float(sol.ordered(case) == case)\n'


@pytest.mark.parametrize(
    ('body', 'found'),
    [
        (f'    cases = [[2, 1], [3]]\n{_OVER_CASES}', 1),
        (f'    cases: list = [[2, 1], [3]]\n{_OVER_CASES}', 1),
        (f'    cases = every = [[2, 1], [3]]\n{_OVER_CASES}', 1),
        (f'    cases = [[2, 1]]\n{_OVER_CASES}', 0),
        (f'    cases = find()\n{_OVER_CASES}', 0),
        (
            '    with open(path) as lines:\n        for line in lines:\n'
            '            return len(line)\n',
            0,
        ),
        (
            '    cases = [[2, 1], [3]]\n'
            '    return first([case for case in cases if case]) is None\n'
            '\n\ndef first(cases):\n    for case in cases:\n        return repr(case)\n',
            0,
        ),
    ],
)
def test_a_name_in_small_letters_is_the_cases_if_it_holds_nothing_else(
    body: str, found: int, tmp_path: Path, local_dg: DeepGym
) -> None:
    assert len(slips(_gym(tmp_path, _VERIFY + body), [], local_dg)) == found


@pytest.mark.parametrize(
    'body',
    [
        # Names that the verifier takes besides the one in the task.
        "    fn = getattr(sol, 'ordered', None) or getattr(sol, 'order_rows', None)\n"
        '    return float(fn([2, 1]) == [1, 2])\n',
        "    if hasattr(sol, 'main'):\n        return 0.0\n"
        '    return float(sol.ordered([]) == [])\n',
        '    return float(sol.sort_rows([]) == [])\n',
        '    return float(sol.halves([]) == [])\n',
        "    name = 'solve' if hasattr(sol, 'solve') else dir(sol)[-1]\n"
        '    return float(getattr(sol, name)([]) == [])\n',
        # Loops that go on, or that are there for the first of something.
        '    for rows, want in CASES:\n        if sol.ordered(rows) != want:\n'
        '            return 0.0\n    return 1.0\n',
        '    for rows in CASES:\n        if not rows:\n            continue\n'
        '        return float(sol.ordered(rows) == sorted(rows))\n',
        '    for rows, want in CASES:\n        if sol.ordered(rows) != want:\n'
        '            return 0.0\n        else:\n            passed = 1.0\n    return passed\n',
        '    for wait in (0, 1, 3):\n'
        '        try:\n            return float(sol.ordered([]) == [])\n'
        '        except TimeoutError:\n            time.sleep(wait)\n',
        '    for wait in (0, 1, 3):\n        with suppress(TimeoutError):\n'
        '            return float(sol.ordered([]) == [])\n',
        '    for last in reversed(LINES):\n        return float(sol.ordered(LINES)[-1] == last)\n',
        '    for word in TEXT.split():\n        return float(sol.ordered(TEXT) == word)\n',
        '    def newest():\n        for line in LINES:\n            return line\n\n'
        '    return float(sol.ordered(LINES)[0] == newest())\n',
        '    for _, line in enumerate(open(path)):\n        return float(line in TEXT)\n',
        '    def first(found):\n        for one in found:\n            return one\n\n'
        '    return float(first(sol.ordered([2, 1])) == 1)\n',
        '    for _ in range(3):\n        return float(sol.ordered([]) == [])\n',
        "    for name, rows in {'one': [2, 1]}.items():\n"
        '        return float(sol.ordered(rows) == [1, 2])\n',
        '    while True:\n        return float(sol.ordered([]) == [])\n',
        # What came of the answer is compared.
        f'{_ROWS}    return float(got == rows)\n',
    ],
)
def test_a_verifier_that_is_right_gets_no_warning(
    body: str, tmp_path: Path, local_dg: DeepGym
) -> None:
    task = f'{_TASK} It has a second one, `sort\\_rows()`, and a third one, _halves_.\n'

    assert slips(_gym(tmp_path, _VERIFY + body, task), [], local_dg) == []


@pytest.mark.parametrize('kind', KINDS)
def test_a_new_gym_gets_none(kind: Kind, tmp_path: Path, local_dg: DeepGym) -> None:
    assert slips(scaffold('new_gym', kind, tmp_path), [], local_dg) == []


@needs_sandbox
@pytest.mark.parametrize(
    ('score', 'reference', 'said'),
    [
        ("float(text == 'Lisbon')", 'Lisbon', 'the reference scores 1, but with a line end 0; '),
        (
            "1.0 if text == 'Lisbon' else 0.5",
            'Lisbon\n',
            'the reference scores 0.5, but without its last line end 1; ',
        ),
        pytest.param(
            f"float(text == 'Lisbon'{' + str()' * 500})",
            'Lisbon',
            'the reference scores 1, but with a line end 0; ',
            id='nests-too-deep-for-other-notices',
        ),
        ("float(text.strip() == 'Lisbon')", 'Lisbon', None),
        ("float(text.strip() == 'Lisbon')", 'Lisbon\n', None),
    ],
)
def test_a_line_end_that_changes_the_score(
    score: str, reference: str, said: str | None, tmp_path: Path, local_dg: DeepGym
) -> None:
    gym = _gym(tmp_path, _TEXT.format(score), 'Which city?\n', reference)

    found = slips(gym, check_env(gym, local_dg), local_dg)

    cure = (
        'an answer can end either way, so compare after strip(), unless the task says how it ends'
    )
    assert found == ([f'verifier.py: {said}{cure}'] if said else [])


@needs_sandbox
@pytest.mark.parametrize(
    'lost',
    [
        {'run_batch.return_value.results': [error_result(SandboxError('it is gone'))]},
        {'run_batch.side_effect': RuntimeError('it is gone')},
    ],
)
def test_a_run_that_is_lost_says_nothing_and_ends_nothing(
    lost: dict[str, object], tmp_path: Path, local_dg: DeepGym
) -> None:
    loop = '    for _ in CASES:\n        print(text)\n        return 1.0\n'
    verifier = _TEXT.format("float(text == 'Lisbon')") + f'\n\ndef unused(text):\n{loop}'
    gym = _gym(tmp_path, verifier, 'Which city?\n', 'Lisbon')
    client = Mock(**lost)

    (said,) = slips(gym, check_env(gym, local_dg), client)

    assert 'this loop returns in its first round' in said
    assert client.run_batch.call_count == 1


@needs_sandbox
@pytest.mark.parametrize(
    ('reference', 'score', 'steady'),
    [(_REFERENCE, '1.0', 'pass'), ('Lisbon', '__import__("random").random()', 'fail')],
)
def test_code_or_a_score_that_varies_is_not_graded_once_more(
    reference: str, score: str, steady: str, tmp_path: Path, local_dg: DeepGym
) -> None:
    gym = _gym(tmp_path, _TEXT.format(score), _TASK, reference)
    checks = check_env(gym, local_dg)
    assert _statuses(checks)['deterministic'] == steady

    assert slips(gym, checks, None) == []  # there is no client to grade it


@needs_sandbox
def test_a_diff_is_not_graded_once_more(tmp_path: Path, local_dg: DeepGym) -> None:
    gym = scaffold('new_gym', 'repo-patch', tmp_path)
    checks = check_env(gym, local_dg)
    assert _statuses(checks)['deterministic'] == 'pass'

    assert slips(gym, checks, None) == []


_LONG = f'{_VERIFY}    size = {" + ".join(["1"] * 1500)}\n    for rows in CASES:\n'
_CHAIN = ''.join(f'        elif rows == {n}:\n            return 0.0\n' for n in range(1500))
_LAST = '        else:\n            return float(sol.ordered(rows) == [])\n'


@pytest.mark.parametrize(
    ('loop', 'found'),
    [
        ('        return float(sol.ordered(rows) == [])\n', 1),
        (f'        if not rows:\n            return 0.0\n{_LAST}', 1),
        (f'        if not rows:\n            return 0.0\n{_CHAIN}{_LAST}', 0),
    ],
)
def test_a_verifier_that_nests_too_deep_ends_no_check(
    loop: str, found: int, tmp_path: Path, local_dg: DeepGym
) -> None:
    assert len(slips(_gym(tmp_path, _LONG + loop), [], local_dg)) == found


def test_a_folder_without_a_verifier_that_can_be_read_gets_none(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    gym = _gym(tmp_path, f'{_VERIFY}{_ROWS}    return float(got == [1, 2, 3])\n')
    task = export_environment(load_environment_dir(gym), tmp_path / 'tasks')
    assert (task / 'task.toml').is_file() and slips(task, [], local_dg) == []

    (gym / 'verifier.py').write_text('def verify(:\n')
    assert slips(gym, [], local_dg) == []
