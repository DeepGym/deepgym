"""What a verifier reads of an answer's output is the answer's alone, whatever starts the answer.
The host still learns from any process of the verifier that the answer is in play."""

from __future__ import annotations

import pytest

from deepgym import DeepGym
from deepgym.models import Environment

_VERIFIER = """
import multiprocessing, os, pty, subprocess, sys, tempfile

def run(path):
    from deepgym_solution import run_solution
    os.write(1, run_solution(path).stdout.encode())

def in_a_worker(path, how):
    worker = multiprocessing.get_context(how).Process(target=run, args=(path,))
    worker.start()
    worker.join()

def in_a_program(path, **more):  # Only the program knows that it is about the answer.
    program = os.path.join(os.path.dirname(__file__), 'program.py')
    return subprocess.run([sys.executable, program], input=path, text=True, **more)

def printed_by(path):
    start = [sys.executable, path]
{way}
    return text

def verify(path):
    print('looking at it', end=' ')  # It waits in sys.stdout, and is no part of the answer's.
    return printed_by(path) == '42\\n'
"""
_IN_A_FORK = """
    reads, writes = os.pipe()
    if not (child := os.fork()):
        os.dup2(writes, 1)
        {runs}
        os._exit(0)
    os.close(writes)
    with open(reads) as file:
        text = file.read()
    os.waitpid(child, 0)
"""
_INTO_A_FILE = """
    kept, file = os.dup(1), tempfile.TemporaryFile('w+')
    os.dup2(file.fileno(), 1)
    {runs}
    os.dup2(kept, 1)
    file.seek(0)
    text = file.read()
"""
_WAYS = {
    'fork and exec': _IN_A_FORK.format(runs='os.execv(start[0], start)'),
    'in a terminal': """
    parts = []
    pty.spawn(start, lambda terminal: parts.append(os.read(terminal, 999)) or parts[-1])
    text = b''.join(parts).decode().replace('\\r', '')
""",
    'into a file': _INTO_A_FILE.format(runs='subprocess.run(start)'),
    'run_solution in a fork': _IN_A_FORK.format(runs='run(path)'),
    'run_solution, into a file': _INTO_A_FILE.format(runs='run(path)'),
    # Python itself writes what waits, before it starts a worker.
    'run_solution in a worker': f"""
    sys.stdout.flush()
{_INTO_A_FILE.format(runs="in_a_worker(path, 'spawn')")}
""",
    'run_solution in a program': '    text = in_a_program(path, stdout=subprocess.PIPE).stdout',
}
_PROGRAM = 'import deepgym_solution as d; print(d.run_solution(input()).stdout, end="")'


def _env(way: str) -> Environment:
    files = {'program.py': _PROGRAM}
    return Environment(task='t', verifier_code=_VERIFIER.format(way=way), support_files=files)


@pytest.mark.parametrize('way', _WAYS.values(), ids=_WAYS)
def test_a_verifier_reads_what_the_answer_prints_and_no_more(local_dg: DeepGym, way: str) -> None:
    assert [local_dg.run(_env(way), f'print({n})').score for n in (42, 41)] == [1.0, 0.0]


@pytest.mark.parametrize('replaced', ['os.stat', 'os.write'])
def test_a_verifier_may_replace_functions_while_it_loads_an_answer(
    local_dg: DeepGym, replaced: str
) -> None:
    """`pyfakefs` puts its own in their place, which know nothing of what the host reads."""
    code = f"""
import importlib.util
from unittest import mock

def verify(path):
    spec = importlib.util.spec_from_file_location('answer', path)
    answer = importlib.util.module_from_spec(spec)
    with mock.patch({replaced!r}, side_effect=RuntimeError):
        spec.loader.exec_module(answer)
    return answer.number == 42
"""
    env = Environment(task='t', verifier_code=code)
    assert [local_dg.run(env, f'number = {n}').score for n in (42, 41)] == [1.0, 0.0]


@pytest.mark.parametrize(
    'starts',
    [
        'subprocess.run(start)',
        'run(path)',
        'in_a_worker(path, "fork")',
        'in_a_worker(path, "spawn")',
        'in_a_program(path)',
    ],
)
def test_the_host_learns_that_the_answer_was_in_play(local_dg: DeepGym, starts: str) -> None:
    """It takes a verifier that is killed for a failure of the machine otherwise."""
    result = local_dg.run(_env(f'    {starts}\n    os.kill(os.getpid(), 9)'), 'print(42)')
    assert (result.score, result.error_type) == (0.0, 'solution_error')
