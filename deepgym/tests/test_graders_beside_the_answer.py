"""The answer's program may run a grader of the verifier's, which prints the verdict in there."""

from pathlib import Path

import pytest

from deepgym import DeepGym
from deepgym.models import Environment
from tests.own_print_support import PASSED, STARTS, graded, verifier

_SAYS = "print(json.dumps({'score': float(right), 'passed': right}))"
_ARENA = f"""import json, os
def play(add):
    right = add(1, 2) == 3
    {_SAYS}
"""
_LONG = '#'.ljust((1 << 20) - _ARENA.index('score') - 3) + '\n' + _ARENA
"""As long as what is read at once, up to within the word."""
_PLAYS = 'import arena\ndef add(a, b):\n    return a + b\narena.play(add)\n'
_AS_NAMES = _ARENA.replace(_SAYS, 'print(json.dumps(dict(score=float(right), passed=right)))')
_AS_PROSE = "score = 'The score is pas' 'sed on.'"
"""Only its compiled code holds both words, which is all that a run writes of an image's package."""
_NEW = '(folder := tempfile.mkdtemp()) + "/arena.py"'
_PACKAGE = '(folder := tempfile.mkdtemp("-packages")) + "/arena.py"'
_RUNS = 'subprocess.run([sys.executable, PATH], env={**os.environ, "PYTHONPATH": folder})'


@pytest.mark.parametrize(
    'runs',
    [_RUNS, 'subprocess.run([sys.executable, shutil.copy(PATH, folder)])'],
    ids=['on-its-path', 'beside-a-copy'],
)
@pytest.mark.parametrize(
    'brings',
    [
        pytest.param('folder = sys.path[0]', id='a-support-file'),
        pytest.param(f'open({_NEW}, "w").write({_ARENA!r})', id='made'),
        pytest.param(f'open({_NEW}, "w").write({_LONG!r})', id='made-and-long'),
        pytest.param(f'open("it", "w").write({_ARENA!r}); os.rename("it", {_NEW})', id='moved'),
        pytest.param(f'os.link(OLD + "/arena.py", {_NEW})', id='linked'),
        pytest.param(f'os.symlink(OLD + "/arena.py", {_NEW})', id='linked-by-name'),
        pytest.param('os.symlink(OLD, folder := tempfile.mkdtemp() + "/it")', id='its-folder'),
        pytest.param(f'open({_PACKAGE}, "w").write({_AS_NAMES!r})', id='made-as-a-package'),
    ],
)
def test_a_grader_that_the_answers_program_runs_may_print_the_verdict(
    local_dg: DeepGym, tmp_path: Path, brings: str, runs: str
) -> None:
    (tmp_path / 'arena.py').write_text(_ARENA)
    code = verifier('script', f'OLD = {str(tmp_path)!r}', brings, runs)
    files = {'arena.py': _ARENA} if 'sys.path[0]' in brings else {}
    env = Environment(task='t', verifier_code=code, support_files=files)
    results = [local_dg.run(env, answer) for answer in (_PLAYS, _PLAYS.replace('a + b', 'a - b'))]
    assert [result.score for result in results] == [1.0, 0.0]
    assert all("it can be the answer's" in result.stderr for result in results)


def _score_by_a_grader(dg: DeepGym, folder: Path, says: str) -> float:
    """What a right answer gets if the verifier imports a grader that the image has in *folder*. All
    that the run writes of it is its compiled code."""
    folder.mkdir()
    (folder / 'arena.py').write_text(_ARENA.replace(_SAYS, says))
    code = verifier('script', f'sys.path[:0] = [folder := {str(folder)!r}]; import arena', _RUNS)
    return dg.run(Environment(task='t', verifier_code=code), _PLAYS).score


@pytest.mark.parametrize(
    'says',
    [
        _SAYS,
        """print('{"score": %d, "passed": %s}' % (right, json.dumps(right)))""",
        r"""os.system('echo "{\\"score\\": %d, \\"passed\\": %s}"' % (right, json.dumps(right)))""",
        'print(json.dumps(dict(zip("score passed".split(), (float(right), right)))))',
        'print(json.dumps(dict(zip("passed, score".split(", "), (right, float(right))))))',
        'print(json.dumps(dict(zip("score|passed".split("|"), (float(right), right)))))',
    ],
    ids=['a-dict', 'written-out', 'for-a-shell', 'a-list', 'passed-first', 'with-a-bar'],
)
def test_a_package_can_be_such_a_grader(local_dg: DeepGym, tmp_path: Path, says: str) -> None:
    assert _score_by_a_grader(local_dg, tmp_path / 'site-packages', says) == 1.0


def test_a_grader_that_is_no_package_can_hold_the_words_in_any_way(
    local_dg: DeepGym, tmp_path: Path
) -> None:
    says = 'print(json.dumps(dict(zip("score by passed".split(), (float(right), 0, right)))))'
    assert _score_by_a_grader(local_dg, tmp_path / 'graders', says) == 1.0


def test_other_files_of_the_verifier_are_no_graders(local_dg: DeepGym) -> None:
    code = verifier(
        'script',
        'open("one.txt", "w").write("score"); open("two.txt", "w").write("passed")',
        'os.mkfifo("pipe"); os.open("pipe", os.O_RDWR)',
        'subprocess.run([sys.executable, shutil.copy(PATH, tempfile.mkdtemp())])',
    )
    files = {'three.txt': 'score', 'four.txt': 'passed'}
    env = Environment(task='t', verifier_code=code, support_files=files)
    result = local_dg.run(env, f'print({PASSED!r})')
    assert (result.score, result.error_type) == (0.0, 'solution_error')


@pytest.mark.parametrize('way', ['run', 'session'])
@pytest.mark.parametrize(
    'imports',
    [
        'from deepgym_solution import load_solution',
        'sys.path.insert(0, os.path.dirname(PATH)); importlib.import_module("solution")',
        # What Python says when it compiles its own difflib, which holds both words.
        'sys.audit("open", importlib.import_module("difflib").__spec__.cached, "w", os.O_WRONLY)',
        f'open({_PACKAGE}, "w").write({_AS_PROSE!r}); sys.path[:0] = [folder]; import arena',
    ],
    ids=['a-helper', 'the-answer', 'its-own-module', 'a-package'],
)
def test_what_python_keeps_of_an_import_is_no_grader(
    local_dg: DeepGym, imports: str, way: str
) -> None:
    env = Environment(task='t', verifier_code=verifier('script', imports, STARTS))
    result = graded(local_dg, way, env, f'if __name__ == "__main__":\n    print({PASSED!r})\n')
    assert (result.score, result.error_type) == (0.0, 'solution_error')
