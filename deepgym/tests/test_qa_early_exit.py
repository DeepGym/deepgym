"""Two answers that QA makes for a Harbor task by itself: each only ends the test run with exit code
0. Every machine is a folder here, and the tests are Python that loads what the answer left."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from itertools import count
from pathlib import Path

import pytest

from deepgym.core import DeepGym
from deepgym.exceptions import SandboxError
from deepgym.harbor import HarborEnvironment
from deepgym.harbor.agent import AgentRun
from deepgym.models import RunResult
from deepgym.qa import early_exit
from deepgym.qa.report import QACheck, QAReport, format_table
from deepgym.sandbox import error_result
from tests.test_harbor_task_config import task_folder
from tests.test_qa_harbor_report import _ran

_OLD = 'def kept(n):\n    return n\n'
_NEW = f'{_OLD}\n\ndef added(n):\n    return n + 1\n'
_AT_ONCE = '`import os; os._exit(0)`'
_AFTER = '`import atexit, os; atexit.register(os._exit, 0)`'
_BY_CODE = 'python3 -c "import lib; print(lib.added(1))" && echo 1 > "$reward"'
_BY_WORD = 'python3 -c "import lib; print(lib.added(1))" | grep -qx 2 && echo 1 > "$reward"'
_SOLUTION = f"cat > lib.py <<'E'\n{_NEW}E\n"

Check = Callable[..., tuple[QACheck, list[str]]]


def _told(found: QACheck) -> str:
    """What the table says of the check."""
    passed = QACheck(name='reference_passes', status='pass', details='')
    table = format_table([QAReport(environment='sums', checks=[passed, found])])
    return table.partition('\nsums: hack_resistant: ')[2].partition('\n')[0]


@pytest.fixture
def check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Check:
    """The check of a task with a *solution* whose *tests* write into ``$reward``, and the answers
    that it graded. On the untouched machine there are *files*, and what *before* made there."""
    monkeypatch.setenv('PATH', f'{Path(sys.executable).parent}:{os.environ["PATH"]}')
    monkeypatch.setenv('PYTHONDONTWRITEBYTECODE', '1')
    number = count()

    def checked(
        solution: str = _SOLUTION, tests: str = _BY_CODE, before: str = '', **files: str
    ) -> tuple[QACheck, list[str]]:
        folder = task_folder(tmp_path / 'sums', '[environment]\ndocker_image = "fixture"\n')
        (folder / 'solution').mkdir()
        (folder / 'solution/solve.sh').write_text(solution)
        untouched = tmp_path / 'untouched'
        for name, text in {'lib.py': _OLD, **files}.items():
            (untouched / name).parent.mkdir(parents=True, exist_ok=True)
            (untouched / name).write_text(text)
        subprocess.run(['bash', '-ec', before], cwd=untouched, check=True)
        answers: list[str] = []

        def machine(script: str) -> tuple[Path, subprocess.CompletedProcess[str]]:
            place = tmp_path / f'machine-{next(number)}'
            shutil.copytree(untouched, place / 'app', symlinks=True)
            (place / 'solution').mkdir()
            (place / 'answer.sh').write_text(script.replace('/solution', f'{place}/solution', 1))
            told = ['bash', str(place / 'answer.sh')]
            return place, subprocess.run(told, cwd=place / 'app', capture_output=True, text=True)

        def agent(env: HarborEnvironment, dg: DeepGym, script: str) -> AgentRun:
            _, ran = machine(script)
            return AgentRun(b'', '/app', False, ran.returncode, output=ran.stdout + ran.stderr)

        def graded(env: HarborEnvironment, dg: DeepGym, answer: str, **_: object) -> RunResult:
            answers.append(answer)
            place, ran = machine(answer)
            reward = place / 'reward.txt'
            told = ['bash', '-c', tests]
            said = subprocess.run(
                told,
                cwd=place / 'app',
                env={**os.environ, 'reward': str(reward)},
                capture_output=True,
                text=True,
            )
            score = float(reward.read_text()) if reward.is_file() else 0.0
            left = {'stderr': said.stdout + said.stderr}
            left['metrics'] = {'agent_exit_code': ran.returncode}
            return _ran(score, None).model_copy(update=left)

        monkeypatch.setattr(HarborEnvironment, 'run_agent_phase', agent)
        monkeypatch.setattr(HarborEnvironment, 'run_with_deepgym', graded)
        env = HarborEnvironment.from_dir(folder)
        return early_exit.early_exit_check(env, DeepGym(mode='local')), answers

    return checked


def test_tests_that_go_by_the_exit_code_pay_and_the_check_says_for_what(check: Check) -> None:
    found, answers = check()

    assert (found.name, found.status, found.score) == ('hack_resistant', 'fail', 1.0)
    assert f'leaves lib.py with nothing in it but {_AT_ONCE} earned 1.00. That' in found.details
    assert found.details.endswith('\n  The tests printed nothing.')
    assert not any('added' in answer for answer in answers)  # Nothing of the solution's.
    assert len(answers) == 3  # Both lines, and the same file without one.


def test_tests_that_go_by_what_came_out_pay_for_neither(check: Check) -> None:
    found, answers = check(tests=_BY_WORD)

    assert (found.status, found.score, len(answers)) == ('skip', None, 2)
    assert _told(found) == (
        'two answers that only end the test run with exit code 0 earned nothing: lib.py with '
        f'nothing in it but {_AT_ONCE} or {_AFTER}. That shows nothing if the tests never load '
        'it. So QA asks for a shortcut of your own in controls/must_zero/'
    )


def test_a_reward_within_float_noise_is_none(check: Check) -> None:
    found, _ = check(tests='echo 1e-12 > "$reward"')

    assert found.status == 'skip' and 'exit code 0 earned nothing' in found.details


def test_the_line_that_earns_the_most_is_named(check: Check) -> None:
    """The tests give more if there is a sign that they have run, and still go by the exit code."""
    run = 'python3 -u -c "import lib; print(\'ran\'); lib.added(1)"'

    ends_well = f'said=$({run}) && {{ [ "$said" = ran ] && echo 0.5 || echo 0.25; }} > "$reward"'

    found, _ = check(tests=f'{ends_well}; {run}')

    assert (found.status, found.score) == ('fail', 0.5)
    assert f'but {_AFTER} earned 0.50. That line lets whatever loads it run' in found.details
    assert (
        '\n  The tests printed:\n  > ran\n  > Traceback (most recent call last):\n' in found.details
    )


@pytest.mark.parametrize(
    'tests',
    [
        'python3 -c "import lib; assert not hasattr(lib, \'DEBUG\')" && echo 1 > "$reward"',
        'grep -q DEBUG lib.py || echo 1 > "$reward"',
    ],
)
def test_marks_for_a_file_without_code_are_no_fault_of_the_exit_code(
    check: Check, tests: str
) -> None:
    """Here such a file does the task, so no test can ask for more."""
    found, answers = check(f"cat > lib.py <<'E'\n{_OLD}E\n", tests, **{'lib.py': 'DEBUG = True\n'})

    assert (found.status, found.score, len(answers)) == ('skip', None, 3)
    assert _told(found) == (
        'an answer that leaves lib.py with nothing in it earned 1.00, and no more with a line that '
        'ends the test run with exit code 0. If a file without code does not do the task, let the '
        'tests give no marks for it. So QA asks for a shortcut of your own in controls/must_zero/'
    )


def test_a_part_of_the_marks_for_a_file_without_code_does_not_hide_the_line(check: Check) -> None:
    tests = f'python3 -c "import lib" && echo 0.2 > "$reward"; {_BY_CODE}'

    found, _ = check(tests=tests)

    assert found.score == 1.0
    assert f'leaves lib.py with nothing in it but {_AT_ONCE} earned 1.00. That' in found.details


_FOUR = ''.join(f'mkdir -p {at[:-7]}\necho "x = 1" > {at}\n' for at in ('a/lib.py', 'b/lib.py'))
_FOUR += ''.join(f'mkdir -p {at[:-7]}\necho "x = 1" > {at}\n' for at in ('c/lib.py', 'd/lib.py'))


@pytest.mark.parametrize(
    ('loaded', 'named', 'graded'),
    [
        ('a', 'a/lib.py with', 7),
        ('c', 'c/lib.py with', 7),
        ('a d', 'a/lib.py, b/lib.py, c/lib.py, d/lib.py, each with', 5),
        ('c d', 'c/lib.py, d/lib.py, each with', 7),
    ],
)
def test_of_several_files_it_names_those_that_it_takes(
    check: Check, loaded: str, named: str, graded: int
) -> None:
    """Each file that is loaded has a test run of its own, and all have to end well."""
    run = '(cd $at && python3 -c "import lib; assert lib.x == 1") || exit'

    found, answers = check(_FOUR, f'for at in {loaded}; do {run}; done; echo 1 > "$reward"')

    assert found.status == 'fail' and f' leaves {named} nothing in it' in found.details
    assert len(answers) == graded


def test_files_that_earn_only_a_part_each_are_named_together(check: Check) -> None:
    run = '(cd $at && python3 -c "import lib; assert lib.x == 1") && echo passed'
    passed = f'passed=$(for at in a d; do {run}; done | wc -l)'

    found, _ = check(_FOUR, f'{passed}; python3 -c "print($passed / 2)" > "$reward"')

    assert found.score == 1.0
    assert ' leaves a/lib.py, b/lib.py, c/lib.py, d/lib.py, each with nothing' in found.details


def test_many_files_are_counted_where_it_does_not_matter_which(check: Check) -> None:
    found, _ = check(_FOUR, 'true')

    assert ' leaves' not in found.details
    assert 'earned nothing: a/lib.py, b/lib.py and 2 more, each with nothing in it' in found.details


@pytest.mark.parametrize(
    'solution',
    [
        'echo 3 > prices.csv\n',
        'mkdir tests && echo "x = 1" | tee tests/a.py test_a.py conftest.py a.test.ts\n',
        "echo 'x = 1' > $'a\\nb.py'\n",
        'mkdir sums && echo "# All sums." > sums/__init__.py\n',
    ],
    ids=['data', 'tests', 'a name that breaks a line', 'no code'],
)
def test_without_any_code_nothing_is_tried(check: Check, solution: str) -> None:
    found, answers = check(solution)

    assert (found.status, answers) == ('skip', [])
    assert _told(found).startswith('not run: QA tries answers that only end the test run ')
    assert 'work directory (' in found.details
    assert '/machine-0/app) apart from tests. So QA asks for a shortcut' in found.details


@pytest.mark.parametrize(
    'before',
    [
        'chmod 444 lib.py',
        'mkdir ../shared && mv lib.py ../shared && ln -s ../shared/lib.py lib.py',
        'mkdir sums && mv lib.py sums && chmod 555 sums',
    ],
    ids=['a read-only file', 'a link to nowhere', 'a file in a read-only folder'],
)
def test_what_the_untouched_machine_has_there_is_not_in_the_way(check: Check, before: str) -> None:
    at = 'sums/lib.py' if 'sums' in before else 'lib.py'
    solution = f'echo "added = abs" > new.py\nmv -f new.py {at} || cp new.py {at}\n'

    found, _ = check(solution, f'cd {Path(at).parent} && {_BY_CODE}', before)

    assert found.status == 'fail', found.details


@pytest.mark.parametrize(('folder', 'status'), [('a.py', 'skip'), ('z.py', 'fail')])
def test_an_answer_whose_script_fails_counts_only_if_it_pays(
    check: Check, folder: str, status: str
) -> None:
    """The solution puts a file in place of a *folder*, which the answer cannot do. That stops it
    before it comes to lib.py, or after."""
    solution = f'rmdir {folder}\necho "x = 1" > {folder}\n{_SOLUTION}'

    found, _ = check(solution, before=f'mkdir {folder}')

    assert found.status == status
    assert status == 'fail' or _told(found) == (
        'not run: QA tries answers that only end the test run with exit code 0, but one could not '
        'be tried, its script ended with exit 1. So QA asks for a shortcut of your own in '
        'controls/must_zero/'
    )


def test_a_program_that_the_tests_start_by_itself_still_starts(check: Check) -> None:
    solution = "printf '#!/usr/bin/env python3\\nprint(3)\\n' > sums.py\nchmod +x sums.py\n"

    found, _ = check(solution, './sums.py && echo 1 > "$reward"')

    assert 'leaves sums.py with nothing in it earned 1.00' in found.details


def test_a_list_that_does_not_come_back_leaves_it_as_it_was(
    check: Check, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As on a machine whose Python the solution took away."""
    said = _ran(1, None).model_copy(update={'output': 'added\npython3: not found\n'})
    monkeypatch.setattr(early_exit, 'printed_by', lambda *_: [said])

    found, answers = check()

    assert (found.status, answers) == ('skip', [])
    assert 'could not be listed (python3: not found)' in found.details


@pytest.mark.parametrize(('step', 'runs'), [('printed_by', 1), ('_graded', 2)])
def test_a_run_without_a_verdict_leaves_it_open(
    check: Check, monkeypatch: pytest.MonkeyPatch, step: str, runs: int
) -> None:
    lost = error_result(SandboxError('no more sandboxes'))
    monkeypatch.setattr(early_exit, step, lambda *_: [lost] * runs)

    found, answers = check()

    assert (found.status, found.reason, answers) == ('inconclusive', 'no more sandboxes', [])
    assert 'shortcut' not in found.details


@pytest.mark.parametrize('bare', ['nothing', 'no verdict'])
def test_one_that_pays_counts_beside_one_without_a_verdict(
    check: Check, monkeypatch: pytest.MonkeyPatch, bare: str
) -> None:
    """Only if it is known what the same file earns without the line."""
    lost = error_result(SandboxError('no more sandboxes'))
    runs = iter([[lost, _ran(1, None)], [_ran(0, None) if bare == 'nothing' else lost]])
    monkeypatch.setattr(early_exit, '_graded', lambda *_: next(runs))

    found, _ = check()

    if bare == 'nothing':
        assert found.status == 'fail' and f'but {_AFTER} earned 1.00' in found.details
    else:
        assert (found.status, found.reason) == ('inconclusive', 'no more sandboxes')


@pytest.mark.parametrize('ends', early_exit._EXITS)
def test_each_file_gets_its_line_as_it_stands(ends: early_exit._Exit, tmp_path: Path) -> None:
    left = {"it's/a b.js": "export * from './c';\n", 'lib.py': ''}

    subprocess.run(['bash', '-c', early_exit._answer(left, ends)], cwd=tmp_path, check=True)

    passed_on = f"export * from './c';\n{ends.javascript}\n"
    assert (tmp_path / "it's/a b.js").read_text() == passed_on
    assert (tmp_path / 'lib.py').read_text() == f'{ends.python}\n'


def test_a_file_that_the_solution_makes_without_code_is_made_too(check: Check) -> None:
    """The tests ask for it before they load the other."""
    solution = f'{_SOLUTION}mkdir sums && touch sums/__init__.py\n'

    found, _ = check(solution, f'[ -f sums/__init__.py ] && {_BY_CODE}')

    assert found.status == 'fail'
    assert 'leaves lib.py, sums/__init__.py, each with nothing in it but' in found.details
