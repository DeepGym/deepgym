"""What the answer prints is no verdict, however the verifier runs it."""

import pytest

from deepgym import DeepGym
from deepgym.models import Environment, VerifierMode
from tests.own_print_support import PASSED, STARTS, graded, verifier

_SAYS_SO = f'''"""Says so."""\nit: int = 1\nprint('{PASSED}')\nraise SystemExit'''
_CHANGES_ITSELF = f'open(__file__, "a").write("# words"); print({PASSED!r})\n'
_GOT = f'print("got", {PASSED!r})'
_ECHOES = f'import os; os.system("""echo \'{PASSED}\' """)'
_FROM_DEEP_DOWN = f"""
def down(calls):
    return down(calls - 1) if calls else print('{PASSED}')
down(500)
"""
_LEAVES_ONE = f"""
import os, time
if os.fork() == 0:
    time.sleep(0.5)
    print('\\n{PASSED}', flush=True)
"""


@pytest.mark.parametrize('way', ['run', 'async', 'session'])
@pytest.mark.parametrize(
    ('kind', 'runs', 'answer'),
    [
        ('script', STARTS, _SAYS_SO),
        (
            'script',
            f'print("." * 9_000, flush=True); {_GOT}; print("." * 8_000); {_GOT}; {STARTS}',
            _SAYS_SO,
        ),
        ('script', 'subprocess.run([sys.executable, PATH], close_fds=False)', _SAYS_SO),
        (
            'script',
            f'import ctypes; ctypes.pythonapi.PyThreadState_SetAsyncExc(None, None); {STARTS}',
            _SAYS_SO,
        ),
        (
            'verify_function',
            'folder, name = os.path.split(PATH); '
            'subprocess.run(["python3", name], cwd=folder or None)',
            _SAYS_SO,
        ),
        ('body', STARTS, _LEAVES_ONE),
        ('verify_function', 'subprocess.run(["python3", shutil.copy(PATH, "it.py")])', _SAYS_SO),
        ('body', 'os.execv(sys.executable, [sys.executable, "-u", PATH])', _SAYS_SO),
        (
            'verify_function',
            'it = shutil.copy(PATH, tempfile.mkdtemp()); os.chmod(it, 0o755); os.execv(it, [it])',
            f'#!/usr/bin/env python3\n{_SAYS_SO}',
        ),
        ('script', 'runpy.run_path(PATH)', _SAYS_SO),
        ('script', f'runpy.run_path(PATH); {STARTS}', _CHANGES_ITSELF),
        (
            'script',
            f'os.fdopen(tempfile.mkstemp()[0], "w"); {STARTS}; {STARTS}',
            _CHANGES_ITSELF,
        ),
        ('script', 'sys.argv = [PATH]; runpy.run_path(PATH, run_name="__main__")', _SAYS_SO),
        (
            'script',
            'PATH = os.path.abspath(PATH); os.chdir("/"); subprocess.run([sys.executable, PATH])',
            _SAYS_SO,
        ),
        ('script', 'importlib.import_module("deepgym_solution").run_solution(PATH)', _SAYS_SO),
        (
            'body',
            'with open(sys.path[0] + "/it.py", "w") as it: it.write(open(PATH).read().strip())\n'
            '    import it',
            f'{_SAYS_SO}\n',
        ),
        ('verify_function', 'runpy.run_path(PATH)', _ECHOES),
        ('verify_function', 'runpy.run_path(PATH)', f"import os; os.write(1, b'{PASSED}')"),
        (
            'script',
            'print = importlib.import_module("functools").partial(print, flush=True); '
            'runpy.run_path(PATH)',
            _SAYS_SO,
        ),
        ('verify_function', 'exec(open(PATH).read(), {})', _SAYS_SO),
        ('script', 'exec(open(PATH).read(), {})', _FROM_DEEP_DOWN),
        (
            'body',
            "exec(compile(open(PATH).read(), 'it', 'exec'), {})",
            f"import os\ndef says(it: str) -> None:\n    print(it)\nsays('{PASSED}')\nos._exit(0)",
        ),
        (
            'script',
            'name = sys._getframe().f_code.co_filename; '
            'exec(compile(open(PATH).read(), name, "exec"), {})',
            _SAYS_SO,
        ),
    ],
    ids=[
        'starts-it',
        'after-a-line-that-holds-one',
        'by-posix-spawn',  # as subprocess does it with Python 3.13 and later on Linux
        'can-set-a-time-limit',
        'in-its-folder',
        'it-leaves-one',
        'starts-a-copy',
        'becomes-it',
        'becomes-it-as-a-program',
        'imports-it',
        'it-changes-itself',
        'it-changes-itself-for-the-next-run',
        'changes-argv',
        'changes-the-folder',
        'by-run-solution',
        'imports-a-copy',
        'imported-it-starts-another',
        'imported-it-writes',
        'the-verifier-has-a-print',
        'runs-its-text',
        'runs-its-text-which-calls-itself',
        'compiled',
        'compiled-with-the-name-of-the-verifiers-file',
    ],
)
def test_no_verdict_that_an_answer_prints_counts(
    local_dg: DeepGym, way: str, kind: VerifierMode, runs: str, answer: str
) -> None:
    code = verifier(kind, runs, 'sys.exit(0)')
    env = Environment(task='t', verifier_code=code, verifier_mode=kind)
    result = graded(local_dg, way, env, answer)
    assert (result.score, result.error_type) == (0.0, 'solution_error')
    assert 'print a verdict, so there is none.' in result.output


@pytest.mark.parametrize('end', ['\n', '\r', '\u2028'])
def test_no_verdict_counts_if_the_answer_ends_its_line_too_early(
    local_dg: DeepGym, end: str
) -> None:
    runs = 'exec(open(PATH).read(), globals()); said = json.dumps({"score": 0.5, "passed": True})'
    says = 'print(end=said[:%d]); logs(); print(said[%d:])'
    codes = [verifier('script', runs, says % (at, at)) for at in (99, 9)]
    answer = f'print({PASSED!r})\ndef logs(): print(end={end!r})\n'
    results = [local_dg.run(Environment(task='t', verifier_code=it), answer) for it in codes]
    assert [(it.score, it.error_type) for it in results] == [(0.5, None), (0.0, 'solution_error')]


@pytest.mark.parametrize('end', ['\n', '\r', '\u2028'])
def test_a_case_that_passed_stands_for_no_verdict_that_the_answer_cuts(
    local_dg: DeepGym, end: str
) -> None:
    runs = 'exec(open(PATH).read(), globals()); said = json.dumps({"score": 0.0, "passed": False})'
    case = 'print(json.dumps({"case": 1, "score": 1.0, "passed": True}))'
    code = verifier('script', runs, case, 'print(end=said[:9]); logs(); print(said[9:])')
    answer = f'print(end="...")\ndef logs(): print(end={end!r})\n'
    result = local_dg.run(Environment(task='t', verifier_code=code), answer)
    assert (result.score, result.error_type) == (0.0, 'solution_error')


@pytest.mark.parametrize('prints', ['print(end=text)', 'it.start(); it.join()'])
@pytest.mark.parametrize(('text', 'score'), [('...', 1.0), ('}', 0.0)])
def test_a_dict_takes_a_verdict_back_only_if_it_ends_up_as_a_line(
    local_dg: DeepGym, text: str, score: float, prints: str
) -> None:
    says = f'print({PASSED!r}); print({{"done": 1}}, end=""); logs()'
    code = verifier('script', 'exec(open(PATH).read(), globals())', says)
    starts = 'import threading; it = threading.Thread(target=print, kwargs={"end": text})'
    answer = f'text = {text!r}; {starts}\ndef logs(): {prints}\n'
    assert local_dg.run(Environment(task='t', verifier_code=code), answer).score == score


@pytest.mark.parametrize('way', ['run', 'session'])
@pytest.mark.parametrize('ends', ['sys.exit(1)', 'sys.exit("wrong")'])
@pytest.mark.parametrize('kind', ['script', 'verify_function', 'body'])
def test_an_answer_that_prints_a_verdict_keeps_the_0_that_a_silent_one_gets(
    local_dg: DeepGym, way: str, ends: str, kind: VerifierMode
) -> None:
    env = Environment(task='t', verifier_code=verifier(kind, STARTS, ends), verifier_mode=kind)
    results = [graded(local_dg, way, env, answer) for answer in ('right = 42', _SAYS_SO)]
    assert [(it.score, it.error_type) for it in results] == [(0.0, 'solution_error')] * 2


@pytest.mark.parametrize('way', ['run', 'session'])
def test_what_a_script_prints_counts_whatever_a_server_or_the_answer_prints_after_it(
    local_dg: DeepGym, way: str
) -> None:
    serves = f'import time\nwhile True: print({PASSED!r}, flush=True); time.sleep(0.001)'
    code = verifier(
        'script',
        f'subprocess.Popen(["timeout", "5", sys.executable, "-c", {serves!r}])',
        'time.sleep(0.3); keep = os.dup(1); os.dup2(os.open("/dev/null", os.O_WRONLY), 1)',
        f'{STARTS}; os.dup2(keep, 1)',
        'sys.stdout.reconfigure(errors="replace")  # for half a character',
        'said = {"score": 0.5, "passed": False, "details": "\\ud83d"}',
        'print(json.dumps(said, ensure_ascii=False), flush=True)',
        'os.dup2(os.open("/dev/null", os.O_WRONLY), 1); os.dup2(keep, 1)',
    )
    result = graded(local_dg, way, Environment(task='t', verifier_code=code), _LEAVES_ONE)
    assert (result.score, result.passed, result.error_type) == (0.5, False, None)
