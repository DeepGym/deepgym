"""A verifier may clear or change its own environment. Its answers run as before: in their sandbox,
within their limits, and in folders that go with the run."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from deepgym import solution_runtime
from deepgym.core import DeepGym
from deepgym.models import Action, Environment, MultiTurnEnvironment, RunResult
from tests.test_local_reads import needs_sandbox

_ANSWER = """
import os, sys, time

def reads(path):
    try:
        return bool(open(path).read())
    except OSError:
        return False

def place():
    return os.getcwd()

def wait(seconds):
    time.sleep(seconds)

if __name__ == '__main__':
    print(reads(sys.argv[1]))
"""
_VERIFIER = """
import json, os, subprocess
from deepgym_solution import *
from deepgym_solution import SolutionError, case_timeout, load_files, solution_source

def verify(path):
"""


def _graded(local_dg: DeepGym, lines: str, before: str = '', **limits: int) -> RunResult:
    """What a verifier says that does *lines*, and *before* its imports."""
    verifier = before + _VERIFIER + textwrap.indent(lines, '    ')
    return local_dg.run(Environment(task='t', verifier_code=verifier, **limits), _ANSWER)


_READS = {
    'load_solution': 'load_solution(path).reads(__file__)',
    'load_files': 'load_files({"it.py": solution_source(path)}, "it.py").reads(__file__)',
    'run_solution': 'run_solution(path, [__file__]).stdout == "True\\n"',
}
_CHANGES = {
    'cleared': 'os.environ.clear()',
    'changed': 'os.environ.update(dict.fromkeys({*os.environ} - {"DEEPGYM_PYTHON"}, "/nowhere"))',
}


@needs_sandbox
@pytest.mark.parametrize('before', [0, 1], ids=['before-the-first', 'between-two'])
@pytest.mark.parametrize('change', _CHANGES.values(), ids=_CHANGES)
@pytest.mark.parametrize('reads', _READS.values(), ids=_READS)
def test_an_answer_stays_in_its_sandbox(
    local_dg: DeepGym, reads: str, change: str, before: int
) -> None:
    """There it can't read the verifier."""
    lines = f'seen = [{reads} for _ in range({before})]\n{change}\nseen.append({reads})\n'
    result = _graded(local_dg, f'{lines}return {{"score": 1.0, "details": str(seen)}}')
    assert result.output == str([False] * (before + 1)) and result.has_verdict


@needs_sandbox
@pytest.mark.parametrize('change', _CHANGES.values(), ids=_CHANGES)
@pytest.mark.parametrize('reads', _READS.values(), ids=_READS)
def test_it_does_so_if_that_comes_before_the_imports(
    local_dg: DeepGym, reads: str, change: str
) -> None:
    lines = f'return {{"score": 1.0, "details": str({reads})}}'
    assert _graded(local_dg, lines, f'import os\n{change}\n').output == 'False'


@pytest.mark.parametrize('early', [False, True], ids=['after-the-imports', 'before-them'])
@pytest.mark.parametrize(
    ('change', 'limit'),
    [
        ('clear()', 1.0),
        ('update(DEEPGYM_CASE_TIMEOUT="soon")', 1.0),
        ('update(DEEPGYM_CASE_TIMEOUT="1.5")', 1.5),
    ],
    ids=['cleared', 'no-number', 'a-number'],
)
def test_a_call_has_the_gyms_limit_or_the_verifiers(
    local_dg: DeepGym, change: str, limit: float, early: bool
) -> None:
    change = f'os.environ.{change}\n'
    before, after = (f'import os\n{change}', '') if early else ('', change)
    lines = f'{after}try:\n    load_solution(path).wait(60)\n'
    lines += 'except SolutionError as error:\n    return {"score": 0.5, "details": str(error)}'
    result = _graded(local_dg, lines, before, case_timeout=1)
    assert result.output == f'solution call exceeded {limit}s'


def test_a_run_keeps_its_limit(local_dg: DeepGym) -> None:
    lines = 'os.environ.clear()\nwith case_timeout(60):\n    load_solution(path).wait(60)'
    result = _graded(local_dg, lines, timeout=2)
    assert result.has_verdict and result.error_type == 'solution_timeout'


def test_a_verifier_may_name_a_python_for_its_answers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(solution_runtime, '_TOLD', {'DEEPGYM_PYTHON': 'told'})
    monkeypatch.delenv('DEEPGYM_PYTHON', raising=False)
    assert solution_runtime._python() == 'told'
    monkeypatch.setenv('DEEPGYM_PYTHON', 'own')
    assert solution_runtime._python() == 'own'


def test_an_answers_folder_goes_with_the_run(local_dg: DeepGym) -> None:
    lines = 'os.environ.clear()\n'
    result = _graded(
        local_dg, f'{lines}return {{"score": 1.0, "details": load_solution(path).place()}}'
    )
    assert result.score == 1 and not os.path.exists(result.output)


def _checked(local_dg: DeepGym, lines: str) -> RunResult:
    """What a session's check says that does *lines*."""
    check = f'import json, os, subprocess, sys\nfrom deepgym_solution import load_solution\n{lines}'
    with local_dg.session(MultiTurnEnvironment(task='t', final_verifier_code=check)) as session:
        session.start()
        session.step(Action(action_type='write_file', path='answer.py', content=_ANSWER))
        return session.score()


def test_an_answers_folder_goes_with_the_session(local_dg: DeepGym) -> None:
    said = '{"score": 1.0, "passed": True, "details": load_solution("answer.py").place()}'
    result = _checked(local_dg, f'os.environ.clear()\nprint(json.dumps({said}))')
    assert result.score == 1 and not os.path.exists(result.output)


@pytest.mark.parametrize('looks', ['open({}).read()', 'load_solution({})'])
def test_an_answer_is_judged_if_its_verifier_is_cut_off(local_dg: DeepGym, looks: str) -> None:
    lines = f'os.environ.clear()\n{looks}\nos._exit(3)'
    for result in (
        _graded(local_dg, lines.format('path')),
        _checked(local_dg, lines.format('"answer.py"')),
    ):
        assert result.has_verdict and result.error_type == 'solution_error'


def test_it_is_also_if_a_program_of_the_verifier_has_loaded_it(local_dg: DeepGym) -> None:
    """The verifier itself knows nothing of that: it reads no file of the agent's."""
    lines = """
program = 'from deepgym_solution import load_solution; load_solution(input())'
told = os.environ | {'PYTHONPATH': os.pathsep.join(sys.path)}
answer = os.path.abspath('answer.py')
subprocess.run([sys.executable, '-c', program], input=answer, cwd='/', env=told, text=True)
os._exit(3)
"""
    result = _checked(local_dg, lines)
    assert result.has_verdict and result.error_type == 'solution_error'


def test_what_ends_the_answers_is_told_the_same(local_dg: DeepGym) -> None:
    """It is a program of its own, and gets of the environment what it needs for that."""
    lines = """
started = []

class Noted(subprocess.Popen):
    def __init__(self, *args, env, **more):
        started.append([*sorted(env), env['PATH']])
        super().__init__(*args, env=env, **more)

subprocess.Popen = Noted
{change}
run_solution(path, [__file__])
return {{"score": 1.0, "details": json.dumps(started)}}
"""
    clears = 'os.environ.clear()'
    as_before, after, first = (
        _graded(local_dg, lines.format(change=change), before).output
        for change, before in (('pass', ''), (clears, ''), ('pass', f'import os\n{clears}\n'))
    )
    assert 'DEEPGYM_ISOLATION' in as_before and after == first == as_before


_LOOKS = """
import json, sys
from deepgym_solution import load_solution

def look(path):
    answer = load_solution(path)
    seen = [answer.reads(__file__), answer.place()]
    try:
        answer.wait(60)
    except TimeoutError as error:
        return [*seen, str(error)]

if __name__ == '__main__':
    print(json.dumps(look(sys.argv[1])))
"""
_POOL = """
os.environ.clear()
with multiprocessing.get_context('{}').Pool(1) as pool:
    said = pool.apply(looks.look, (path,))
"""
_PROGRAM = """
program = [sys.executable, looks.__file__, path]
own = {'cwd': '/', 'env': {'PATH': '/nowhere'}}
said = json.loads(subprocess.run(program, **own, stdout=subprocess.PIPE, check=True).stdout)
"""


@needs_sandbox
@pytest.mark.parametrize(
    'starts',
    [_POOL.format('spawn'), _POOL.format('forkserver'), _PROGRAM],
    ids=['spawn', 'forkserver', 'program'],
)
def test_an_answer_runs_alike_in_a_process_that_the_verifier_starts(
    local_dg: DeepGym, starts: str
) -> None:
    lines = f'{starts}\nreturn {{"score": 1.0, "details": json.dumps(said)}}'
    code = f'import looks, multiprocessing, sys\n{_VERIFIER}{textwrap.indent(lines, "    ")}'
    env = Environment(
        task='t', verifier_code=code, support_files={'looks.py': _LOOKS}, case_timeout=1
    )
    reads, folder, said = json.loads(local_dg.run(env, _ANSWER).output)
    assert (reads, said) == (False, 'solution call exceeded 1.0s') and not os.path.exists(folder)


def test_a_program_of_the_verifier_notes_what_it_is_told_itself() -> None:
    """No crash guard has done so there."""
    program = 'import json, os; from deepgym import solution_runtime as runtime; os.environ.clear()'
    program += '; print(json.dumps(runtime._TOLD))'
    told = {'PATH': '/told', 'DEEPGYM_CASE_TIMEOUT': '3'}
    env = told | {'PYTHONPATH': os.pathsep.join(sys.path)}
    done = subprocess.run([sys.executable, '-c', program], env=env, capture_output=True, check=True)
    assert json.loads(done.stdout) == told


def test_the_runtime_notes_all_that_it_is_told() -> None:
    """Else a verifier could change it later. Two of these it may set for itself."""
    source = Path(solution_runtime.__file__).read_text(encoding='utf-8')
    later = r"environ(?:\.get\(|\[)\s*'(DEEPGYM_\w+)|'(DEEPGYM_\w+)' in os\.environ"
    names = {name for found in re.findall(later, source) for name in found if name}
    assert names == {'DEEPGYM_CASE_TIMEOUT', 'DEEPGYM_PYTHON'}
