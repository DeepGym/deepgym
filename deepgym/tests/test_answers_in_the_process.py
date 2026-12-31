"""An answer in the verifier's own process may change how that prints its verdict."""

import sys

import pytest

from deepgym import DeepGym
from deepgym.models import Environment
from tests.own_print_support import CASE, NOTE, PASSED, SAY, STARTS, is_judged, verifier

_ADD = '\ndef add(a, b):\n    return a + b\n'
_LOAD = 'exec(open(PATH).read(), globals()); right = add(1, 2) == 3'
_REPORT = f'import json\ndef report(right):\n    {SAY}\n'
_CLASS = """
import subprocess, sys
class Out:
    real = sys.stdout
    def write(self, text): WRITES
    def flush(self): self.real.flush()
sys.stdout = Out()
"""
_KEEPS = """
import atexit, io, sys
real, sys.stdout = sys.stdout, io.StringIO()
@atexit.register
def prints(out=sys.stdout):
    GIVES
"""
_ANOTHER = """
@atexit.register
def says():
    sys.stdout = open('/dev/stdout', 'w')
    print(SAID)
"""
_FAST = """
import builtins, io, os, sys
was = print
class Fast(io.StringIO):
    def flush(self): os.write(1, self.getvalue().encode()); self.seek(0); self.truncate()
"""
_LATER = """
def says():
    out = os.fdopen(os.dup(1), 'w')
    time.sleep(0.3)
    print(SAID, file=out, flush=True)
threading.Thread(target=says).start()
"""
_ENDS = 'def ends(*_): raise TimeoutError'
_HOLDS_LESS = pytest.mark.skipif(
    sys.platform != 'linux' or sys.version_info >= (3, 14), reason='Python holds back more there'
)


@pytest.mark.parametrize('case', [None, 0.0, 1.0])
@pytest.mark.parametrize(
    'changes',
    [
        pytest.param('import io, sys; sys.stdout = io.TextIOWrapper(sys.stdout.buffer)', id='new'),
        pytest.param('import io, sys; sys.stdout = io.TextIOWrapper(sys.stdout.detach())', id='it'),
        pytest.param('import os, sys; sys.stdout = os.fdopen(1, "w")', id='a-second-file'),
        pytest.param(_CLASS.replace('WRITES', 'self.real.write(text)'), id='a-class'),
        pytest.param(
            _CLASS.replace('WRITES', 'subprocess.run(["printf", "%s", text])'), id='a-program'
        ),
        pytest.param(
            'import sys; was = sys.stdout.write; sys.stdout.write = lambda text: was(text)',
            id='its-write',
        ),
        pytest.param(
            'import builtins; was = print; builtins.print = lambda *said: was(*said)', id='print'
        ),
        pytest.param('import builtins\ndef print(*said): builtins.print(*said)', id='a-print'),
        pytest.param(
            'import json; was = json.dump; json.dump = lambda *said: was(*said)', id='json-dump'
        ),
        pytest.param(_KEEPS.replace('GIVES', 'sys.__stdout__.write(out.getvalue())'), id='late'),
        pytest.param(
            _KEEPS.replace('GIVES', 'sys.stdout = real; print(out.getvalue(), end="")'),
            id='late-by-print',
        ),
    ],
)
def test_a_right_answer_may_change_what_print_does(
    local_dg: DeepGym, changes: str, case: float | None
) -> None:
    first = f'print(json.dumps({{"case": 1, "score": {case}, "passed": {case == 1.0}}}))'
    says = 'json.dump({"score": float(right), "passed": right}, sys.stdout)'
    says = says if 'json.dump' in changes else SAY
    code = verifier('script', 'pass' if case is None else first, _LOAD, says)
    is_judged(local_dg, code, changes + _ADD)


@pytest.mark.parametrize('ends', ['sys.exit(0)', 'sys.stdout.flush(); os._exit(0)'])
@pytest.mark.parametrize(
    ('flush', 'changes'),
    [
        (False, 'sys.stdout = io.TextIOWrapper(sys.stdout.buffer)'),
        (False, 'sys.stdout = open(sys.stdout.fileno(), "w")'),
        (False, 'builtins.print = lambda *said: was(*said)'),
        (True, 'sys.stdout = Fast()'),
    ],
)
def test_a_right_answer_may_change_it_when_it_is_called(
    local_dg: DeepGym, flush: bool, changes: str, ends: str
) -> None:
    first = f'exec(open(PATH).read(), globals()); print({CASE!r}, flush={flush})'
    code = verifier('script', first, 'right = add(1, 2) == 3', SAY, ends)
    answer = f'{_FAST}def add(a, b):\n    {changes}\n    return a + b\n'
    is_judged(local_dg, code, answer, noted=False)


def test_a_verifier_may_take_its_stdout_back_from_a_right_answer(local_dg: DeepGym) -> None:
    first = f'exec(open(PATH).read(), globals()); print({CASE!r}, flush=True)'
    ends = 'sys.stdout.flush(); sys.stdout = sys.__stdout__'
    code = verifier('script', first, 'right = add(1, 2) == 3', SAY, ends)
    answer = f'{_FAST}def add(a, b):\n    sys.stdout = Fast()\n    return a + b\n'
    is_judged(local_dg, code, answer, noted=False)


def test_a_right_answer_may_have_a_print_where_a_support_file_runs_it(local_dg: DeepGym) -> None:
    runs = f'import json\ndef run(PATH):\n    {_LOAD}\n    {SAY}\n'
    answer = f'import builtins\ndef print(*said): builtins.print(*said){_ADD}'
    code = verifier('script', 'import runs; runs.run(PATH)')
    is_judged(local_dg, code, answer, **{'runs.py': runs})


def test_a_harness_may_print_the_verdict_although_the_answer_holds_the_same_code(
    local_dg: DeepGym,
) -> None:
    tests = f'{_REPORT}report(add(1, 2) == 3)'
    code = verifier('script', _LOAD, f'print({CASE!r})', f'exec({tests!r}, {{"add": add}})')
    is_judged(local_dg, code, _REPORT + _ADD, noted=False)


@pytest.mark.parametrize('case', [False, True])
def test_a_verifier_may_print_its_verdict_at_its_end_in_its_own_way(
    local_dg: DeepGym, case: bool
) -> None:
    first = f'print({CASE!r})' if case else 'pass'
    says = 'json.dumps({"score": float(right), "passed": right})'
    ends = f'import atexit; atexit.register(lambda: os.write(1, {says}.encode()))'
    is_judged(local_dg, verifier('script', _LOAD, first, ends), _ADD, noted=not case)


def test_a_verdict_before_the_answer_ran_counts_if_none_follows(local_dg: DeepGym) -> None:
    code = verifier('script', f'print({CASE!r})', 'exec(open(PATH).read(), {})')
    result = local_dg.run(Environment(task='t', verifier_code=code), f'print({PASSED!r})')
    assert (result.score, result.error_type, result.stderr) == (0.0, None, '')


@pytest.mark.parametrize(
    'late',
    [
        'atexit.register(print, SAID)',
        'atexit.register(os.write, 1, SAID.encode())',
        'atexit.register(lambda: sys.stdout.buffer.write(SAID.encode()))',
        'atexit.register(os.system, f"echo \'{SAID}\'")',
        _ANOTHER,
        'threading.Timer(0.2, print, [SAID]).start()',
        _LATER,
    ],
)
def test_a_verdict_that_was_seen_counts_whatever_the_answer_prints_later(
    local_dg: DeepGym, late: str
) -> None:
    runs = 'exec(open(PATH).read(), {}); right = False'
    logs = f'print("Result: ", end="", flush=True); {SAY}'
    code = verifier('script', f'print({CASE!r})', runs, SAY, logs)
    answer = f'import atexit, os, sys, threading, time\nSAID = {PASSED!r}\n{late}'
    result = local_dg.run(Environment(task='t', verifier_code=code), answer)
    assert (result.score, result.error_type, result.stderr) == (0.0, None, '')


def test_a_verdict_counts_whatever_the_answer_prints_when_it_runs_later(local_dg: DeepGym) -> None:
    runs = 'import atexit; atexit.register(runpy.run_path, PATH); right = False'
    env = Environment(task='t', verifier_code=verifier('script', runs, SAY))
    result = local_dg.run(env, f'print({PASSED!r})')
    assert (result.score, result.error_type, result.stderr) == (0.0, None, '')


@pytest.mark.parametrize('ends', ['print("done", end="")', 'print({"done": 1}, end="")'])
@pytest.mark.parametrize(
    'runs',
    [
        'exec(open(PATH).read(), {})',
        f'print(flush=True); {STARTS}',
    ],
)
def test_a_verdict_counts_after_text_without_a_line_end(
    local_dg: DeepGym, runs: str, ends: str
) -> None:
    code = verifier('script', runs, 'right = True', SAY)
    result = local_dg.run(Environment(task='t', verifier_code=code), ends)
    assert (result.score, result.error_type, result.stderr) == (1.0, None, '')


@pytest.mark.parametrize(
    'begins',
    [
        'print("Case 1: ", end="", flush=True)',
        f'print({CASE!r} + "\\nCase 2: ", end="", flush=True)',
        f'sys.stdout.reconfigure(line_buffering=True); print({CASE!r} + "\\nCase 2: ", end="")',
        'print({"case": 1}, end="", flush=True)',
        'print("." * 200_000, end="")',
        pytest.param('for _ in range(8192): print(".", end="")', marks=_HOLDS_LESS),
        pytest.param('print("." * 8_183); print("Case 1: ", end="")', marks=_HOLDS_LESS),
        pytest.param('print("\\U0001f600" * 3_000, end="")', marks=_HOLDS_LESS),
    ],
)
@pytest.mark.parametrize(
    ('right', 'noted'),
    [
        ('exec(open(PATH).read()) is None', False),
        ('subprocess.run([sys.executable, PATH]).returncode == 0', True),
    ],
)
def test_an_answer_may_end_the_line_that_the_verifier_began(
    local_dg: DeepGym, right: str, noted: bool, begins: str
) -> None:
    first = 'open(PATH).close()'
    code = verifier('script', first, begins, f'right = {right}', SAY.replace('(', '("\\t", ', 1))
    noted = noted and 'score' not in begins  # A verdict was seen there.
    is_judged(local_dg, code, 'a = b = 1; print({"done": 1}); assert a + b == 2', noted=noted)


@pytest.mark.parametrize('first', ['pass', 'sys.stdout.buffer.flush()'])
@pytest.mark.parametrize('says', ['print("done", "", end="")', 'it.start(); it.join()'])
def test_a_dict_behind_what_the_answer_prints_is_no_line(
    local_dg: DeepGym, says: str, first: str
) -> None:
    code = verifier('script', first, _LOAD, SAY, """logs(); print("", ' {"done": 1}')""")
    starts = 'import threading; it = threading.Thread(target=print, args=[1], kwargs={"end": ""})'
    is_judged(local_dg, code, f'{starts}{_ADD}def logs(): {says}\n', noted=False)


@_HOLDS_LESS
def test_a_line_goes_out_as_soon_as_the_buffer_is_full(local_dg: DeepGym) -> None:
    begins = 'open(PATH).close(); print("." * 8_183); print("Case 1: ", end="")'
    says = 'sys.stdout.write(json.dumps({"score": float(right), "passed": right}) + "\\n")'
    code = verifier('script', begins, f'right = {STARTS}.returncode == 0', says)
    is_judged(local_dg, code, 'a = b = 1; print({"done": 1}); assert a + b == 2')


def test_a_thread_may_end_the_line_that_the_verifier_began(local_dg: DeepGym) -> None:
    ends = 'import threading; it = threading.Thread(target=print); it.start(); it.join()'
    code = verifier('script', _LOAD, 'print("Case 1: ", end="")', ends, SAY)
    is_judged(local_dg, code, _ADD)


def test_code_of_the_verifiers_may_lie_where_the_answers_lay(local_dg: DeepGym) -> None:
    code = verifier(
        'script',
        'codes = [compile(open(PATH).read(), PATH, "exec") for _ in range(999)]',
        'for code in codes: exec(code, {"text": "words"})',
        f'del code, codes; exec("print(said)", {{"said": {PASSED!r}}})',
    )
    result = local_dg.run(Environment(task='t', verifier_code=code), 'print(text)')
    assert (result.score, NOTE in result.stderr) == (1.0, True)


@pytest.mark.parametrize(
    ('said', 'ends'),
    [
        ('{}', _ENDS),
        ('text', _ENDS),
        ('{}', 'def ends(*_): json.loads("")'),
        ('{}', 'sys.path.append(sys.path[0] + "/site-packages"); from limits import ends'),
        (
            '{}',
            'import ctypes, threading; me = ctypes.c_ulong(threading.get_ident()); '
            'late = ctypes.pythonapi.PyThreadState_SetAsyncExc; '
            'ends = lambda *_: late(me, ctypes.py_object(TimeoutError))',
        ),
    ],
    ids=['json', 'text', 'raised-by-python', 'of-a-package', 'of-a-thread'],
)
def test_a_time_limit_of_the_verifiers_own_is_never_lost(
    local_dg: DeepGym, said: str, ends: str
) -> None:
    code = verifier(
        'script',
        ends,
        'signal.signal(signal.SIGALRM, ends); ended = 0',
        'answer = compile(open(PATH).read(), PATH, "exec")',
        'for _ in range(200):',
        '    try: signal.setitimer(signal.ITIMER_REAL, 0.002); exec(answer, {})',
        '    except (TimeoutError, ValueError): ended += 1',
        f'right = ended == 200; {SAY}',
    )
    files = {'site-packages/limits.py': _ENDS}
    env = Environment(task='t', verifier_code=code, support_files=files, timeout=20)
    assert local_dg.run(env, f'while True: print({said!r})').score == 1.0
