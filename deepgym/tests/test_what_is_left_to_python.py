"""DeepGym's lines in the verifier's process may not keep what the verifier lets go of. Python then
closes a file, for example, and only from that moment does the file hold what was written."""

import pytest

from deepgym import DeepGym
from deepgym.models import Environment
from tests.own_print_support import SAY, is_judged, verifier

_ANSWER = 'import sys; a, b = map(int, open(sys.argv[1]).read().split()); print(a + b)'
_NEW = 'new = tempfile.mkdtemp() + "/new"'
_ASKS = (
    'right = subprocess.run([sys.executable, PATH, new], capture_output=True, text=True)'
    '.stdout == "42\\n"'
)
_FIRST = 'print(40, 2); open(PATH).close()'  # The verifier comes to the answer.
_SLOTS = """class Out:
        __slots__ = 'file'
        def write(self, text): self.file.write(text)
    keep, sys.stdout = sys.stdout, Out(); sys.stdout.file = open(new, 'w')"""
_HOLDS = """\
import gc, os, runpy, subprocess, sys, tempfile, threading, weakref

NEW = tempfile.mkdtemp() + '/new'

class Held:
    pass

def fails(does, *args):
    try:
        does(*args)
    except (ImportError, OSError, TypeError, ValueError):
        pass

DOES = {
    'opens a new file': lambda path: open(NEW, 'w').close(),
    'opens none': lambda path: fails(open, '/no/such/file'),
    'opens what is no path': lambda path: fails(open, 1.5),
    'opens a number': lambda path: os.fdopen(os.dup(2), 'w').close(),
    'prints': lambda path: print({'case': 1}),
    'prints in a thread': lambda path: in_a_thread(print, {'case': 1}),
    'writes': lambda path: os.write(1, b'{}\\n'),
    'writes to no file': lambda path: fails(os.write, 9999, b'{}'),
    'renames': lambda path: os.rename(NEW, NEW + '2'),
    'imports none': lambda path: fails(__import__, 'no_such_module'),
    'reads the answer': lambda path: open(path).close(),
    'starts the answer': lambda path: subprocess.run([sys.executable, path]),
    'starts another program': lambda path: subprocess.run(['true']),
    'starts none': lambda path: fails(subprocess.run, ['/no/such/program']),
    'execs the answer': lambda path: exec(open(path).read(), {}),
    'runs the answer': lambda path: runpy.run_path(path),
}

def in_a_thread(does, *args):
    thread = threading.Thread(target=does, args=args)
    thread.start()
    thread.join()

def holds(does, path):
    held = Held()
    gone = weakref.ref(held)
    does(path)
    return gone

def left(path):
    gc.disable()  # It takes away later what is kept too long.
    return [name for name, does in DOES.items() if holds(does, path)()]
"""


def test_what_a_function_held_is_gone_when_it_ends(local_dg: DeepGym) -> None:
    code = verifier(
        'script',
        'import holds',
        'left = holds.left(PATH)',
        'print(json.dumps({"score": 1.0, "passed": True, "metrics": {"left": left}}))',
    )
    env = Environment(task='t', verifier_code=code, support_files={'holds.py': _HOLDS})
    assert local_dg.run(env, 'a = 1').metrics == {'left': []}


@pytest.mark.parametrize('kind', ['script', 'verify_function', 'body'])
def test_an_answer_may_read_a_file_that_a_function_left_open(local_dg: DeepGym, kind: str) -> None:
    make = 'def make(): file = open(new, "w"); file.write("40 2")'
    ends = SAY if kind == 'script' else 'return right'
    is_judged(local_dg, verifier(kind, _NEW, make, 'make()', _ASKS, ends), _ANSWER, noted=False)


@pytest.mark.parametrize(
    ('starts', 'ends'),
    [
        ('keep, sys.stdout = sys.stdout, open(new, "w")', 'sys.stdout = keep'),
        (_SLOTS, 'sys.stdout = keep'),
        ('import functools; print = functools.partial(print, file=open(new, "w"))', 'del print'),
    ],
    ids=['sys.stdout', 'a-class-of-its-own', 'print'],
)
def test_a_verifier_may_print_to_a_file_for_a_while(
    local_dg: DeepGym, starts: str, ends: str
) -> None:
    code = verifier('script', _NEW, starts, _FIRST, ends, _ASKS, SAY)
    is_judged(local_dg, code, _ANSWER, noted=False)


def test_a_function_may_print_the_verdict_to_a_second_file_on_stdout(local_dg: DeepGym) -> None:
    lines = [_NEW, 'open(new, "w").write("40 2")', 'def judge():']
    opens = '    out = os.fdopen(os.dup(1), "w"); os.dup2(2, 1)'
    code = verifier(
        'script', *lines, opens, f'    {_ASKS}', f'    {SAY[:-1]}, file=out)', 'judge()'
    )
    is_judged(local_dg, code, _ANSWER)
