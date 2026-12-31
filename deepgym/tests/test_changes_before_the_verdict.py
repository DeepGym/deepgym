"""A verifier may change all that its run began with before it gives its verdict."""

import pytest

from deepgym import DeepGym
from deepgym.models import Environment
from tests.own_print_support import CASE, PASSED, graded, verifier

# None of these holds the words of a verdict, see test_graders_beside_the_answer.py.
_GRADER = """
import json, os, subprocess, sys
ran = subprocess.run([sys.executable, os.environ['ANSWER']], capture_output=True)
good = ran.stdout == b'42\\n'
print(json.dumps({'sc' 'ore': float(good), 'pas' 'sed': good}))
"""
_MADE = f"""grader = tempfile.mkdtemp() + '/made.py'; open(grader, 'w').write({_GRADER!r})"""
_CAME = 'grader = sys.path[0] + "/came.py"'
_BY_PATH = 'sys.argv = ["", grader]; runpy.run_path(grader)'
_BY_NAME = 'sys.argv = ["", grader]; subprocess.run([sys.executable, *sys.argv[1:]])'
# These stand in the answer's own file, whose first line is the answer's.
_TESTS = """
import json
good = open(__file__).readline() == 'print(42)\\n'
print(json.dumps({'sc' 'ore': float(good), 'pas' 'sed': good}))
"""
_ADDS = f'open(PATH, "a").write({_TESTS!r})'
_ADDS_BY_SHELL = f'subprocess.run(["sh", "-c", f"cat >> {{PATH}}"], input={_TESTS!r}, text=True)'
_WRITES = f'shutil.move(PATH, os.environ["ANSWER"]); open(PATH, "w").write({_GRADER!r})'
_RUNS = 'subprocess.run([sys.executable, PATH])'
_SAYS = f'exec({_GRADER!r}.replace("print", "says"), {{"says": print}})'


@pytest.mark.parametrize('way', ['run', 'session'])
@pytest.mark.parametrize(
    'changes',
    [
        pytest.param([_MADE, _BY_PATH], id='its-grader-is-argv-1'),
        pytest.param([_MADE, _BY_NAME], id='its-grader-is-argv-1-and-a-program'),
        pytest.param([_CAME, _BY_PATH], id='a-support-file-is-argv-1'),
        pytest.param([_CAME, _BY_NAME], id='a-support-file-is-argv-1-and-a-program'),
        pytest.param(['sys.argv = ["prog"]', _SAYS], id='argv-without-the-answer'),
        pytest.param(['sys.argv[:] = []', _SAYS], id='argv-emptied'),
        pytest.param(['os.chdir("/"); os.environ.pop("PATH")', _SAYS], id='another-folder'),
        pytest.param([_SAYS, 'os.write = lambda *_: 0'], id='os-write-replaced'),
        pytest.param([_ADDS, _RUNS], id='tests-in-the-answers-file'),
        pytest.param(
            [_ADDS_BY_SHELL, f'print({CASE!r}, flush=True)', _RUNS],
            id='tests-in-the-answers-file-by-a-shell',
        ),
        pytest.param([_ADDS, 'runpy.run_path(PATH)'], id='tests-in-the-answers-file-imported'),
        pytest.param([_WRITES, _RUNS], id='a-grader-in-its-place'),
        pytest.param([_WRITES, 'runpy.run_path(PATH)'], id='a-grader-in-its-place-imported'),
    ],
)
def test_the_verdict_of_a_verifier_counts_whatever_it_changed(
    local_dg: DeepGym, way: str, changes: list[str]
) -> None:
    if way == 'session' and _CAME in changes:
        pytest.skip('a session has no support files')
    copied = 'os.environ["ANSWER"] = shutil.copy(PATH, tempfile.mkdtemp())'
    code = verifier('script', copied, *changes)
    env = Environment(task='t', verifier_code=code, support_files={'came.py': _GRADER})
    env = env if way == 'run' else env.model_copy(update={'support_files': {}})
    answers = ('print(42)\n', f'print({PASSED!r})\n')
    assert [graded(local_dg, way, env, answer).score for answer in answers] == [1.0, 0.0]


@pytest.mark.parametrize('replaced', ['None', 'lambda *_: 1 / 0'])
def test_an_answer_may_print_json_in_a_verifier_without_open(
    local_dg: DeepGym, replaced: str
) -> None:
    code = verifier(
        'script',
        'import builtins, contextlib; text = open(PATH).read()',
        f'builtins.open = {replaced}',
        'exec(text, said := {}); good = said["it"] == 42',
        'print(json.dumps({"score": float(good), "passed": good}))',
    )
    env = Environment(task='t', verifier_code=code)
    answers = [f'print({PASSED!r}); it = {it}' for it in (42, 41)]
    assert [local_dg.run(env, answer).score for answer in answers] == [1.0, 0.0]
