"""What a verifier reads of an answer's output is the answer's alone, whatever starts the answer.
That the host learns of the answer all the same is in test_answer_in_play.py."""

from __future__ import annotations

import sys

import pytest

from deepgym import DeepGym
from deepgym.models import Environment

_VERIFIER = """
import contextlib, multiprocessing, os, pty, runpy, subprocess, sys, tempfile, threading, time
from unittest import mock

def run(path, says=''):
    from deepgym_solution import run_solution
    if says:
        print(says, end='', flush=True)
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
_INTO_A_PIPE = """
    kept, (reads_own, writes_own) = os.dup(1), os.pipe()
    os.dup2(writes_own, 1)
    os.close(writes_own)
    {runs}
    os.dup2(kept, 1)
    {reads}open(reads_own).read()
"""
_INTO_A_PIPE_READ_BY_A_FORK = """
    kept, (reads_own, writes_own), file = os.dup(1), os.pipe(), tempfile.TemporaryFile('w+')
    if not (reader := os.fork()):
        os.close(writes_own)
        while part := os.read(reads_own, 999):
            os.write(file.fileno(), part)
        os._exit(0)
    os.dup2(writes_own, 1)
    os.close(writes_own)
    {runs}
    os.dup2(kept, 1)
    os.waitpid(reader, 0)
    file.seek(0)
    text = file.read()
"""
_INTO_A_PROGRAM = """
    kept, file = os.dup(1), tempfile.TemporaryFile('w+')
    program = subprocess.Popen(['cat'], stdin=subprocess.PIPE, stdout=file)
    os.dup2(program.stdin.fileno(), 1)
    program.stdin.close()
    {runs}
    os.dup2(kept, 1)
    program.wait()
    file.seek(0)
    text = file.read()
"""
_IN_A_WORKER = """
    kept, (reads, writes) = os.dup(1), os.pipe()
    os.dup2(writes, 1)
    worker = multiprocessing.get_context('spawn').Process(target=run, args=(path, {says!r}))
    worker.start()
    os.dup2(kept, 1)  # The worker alone has that stdout now.
    worker.join()
    text = os.read(reads, 99).decode()  # What multiprocessing starts besides keeps it open.
"""
_THROUGH_A_TEE = """
    tee = subprocess.Popen(['tee', os.devnull], stdin=subprocess.PIPE)
    os.dup2(tee.stdin.fileno(), 1)
    {runs}
"""
_INTO_A_TEE = """
    with tempfile.NamedTemporaryFile('r') as file:
        with subprocess.Popen(['tee', file.name], stdin=subprocess.PIPE) as tee:
            {runs}
        text = file.read()
"""
_READS_A_TERMINAL = """
    parts = []
    with contextlib.suppress(OSError):  # Linux says so at the end.
        while part := os.read(terminal, 999):
            parts.append(part)
    text = b''.join(parts).decode().replace('\\r', '')
"""
_IN_A_TERMINAL = f"""
    child, terminal = pty.fork()
    if not child:
        {{runs}}
        os._exit(0)
{_READS_A_TERMINAL}
    os.waitpid(child, 0)
"""
_BESIDE_A_THREAD = '    threading.Thread(target=time.sleep, args=(1,)).start()\n'
_OWN_STDOUT_AWAY = {
    'into a pipe': _INTO_A_PIPE.format(runs='subprocess.run(start)', reads='text = '),
    'into a file': _INTO_A_FILE.format(runs='subprocess.run(start)'),
    'run_solution, into a file': _INTO_A_FILE.format(runs='run(path)'),
}
_WITHOUT_STAT = "mock.patch('os.stat', side_effect=OSError).start(); os.execv(start[0], start)"
_FLUSH = '    sys.stdout.flush()\n'  # Else what waits there goes where the stdout leads meanwhile.
# Where nobody can tell whether a line was begun, that ends first. The guard and the runtime do it.
_ENDS = "    text = text.lstrip('\\n')\n"
_WAYS = {name: _FLUSH + way for name, way in _OWN_STDOUT_AWAY.items()} | {
    'fork and exec': _IN_A_FORK.format(runs='os.execv(start[0], start)'),
    'fork and exec, beside a thread': _BESIDE_A_THREAD
    + _IN_A_FORK.format(runs='os.execv(start[0], start)'),
    'run_solution in a fork, beside a thread': _BESIDE_A_THREAD
    + _IN_A_FORK.format(runs='run(path)'),
    'fork and exec, into a pipe': _FLUSH
    + _INTO_A_PIPE.format(
        runs='os.fork() or os.execv(start[0], start); os.wait()', reads='text = '
    ),
    'run_solution in a fork, into a pipe': _FLUSH
    + _INTO_A_PIPE.format(runs='os.fork() or run(path) or os._exit(0); os.wait()', reads='text = '),
    'fork and exec, with a stdout of its own': _FLUSH
    + _INTO_A_PIPE.format(
        runs=_IN_A_FORK.format(runs='os.closerange(3, 99); os.execv(start[0], start)'),
        reads='text += ',
    ),
    'in a terminal': """
    parts = []
    pty.spawn(start, lambda terminal: parts.append(os.read(terminal, 999)) or parts[-1])
    text = b''.join(parts).decode().replace('\\r', '')
""",
    'run_solution in a terminal': _IN_A_TERMINAL.format(runs='run(path)'),
    'into a program': _FLUSH + _INTO_A_PROGRAM.format(runs='subprocess.run(start)') + _ENDS,
    'into a pipe that a fork reads': _FLUSH
    + _INTO_A_PIPE_READ_BY_A_FORK.format(runs='subprocess.run(start)')
    + _ENDS,
    'run_solution in a fork': _IN_A_FORK.format(runs='run(path)'),
    # What the verifier itself does there adds nothing either.
    'into a file, with texts of its own': "    print('and once more')\n"
    + _INTO_A_FILE.format(runs="subprocess.run(start); print('it has run', flush=True)")
    + "    text = text.removeprefix('looking at it and once more\\n')\n"
    + "    text = text.removesuffix('it has run\\n')\n",
    'into a file, twice': _FLUSH
    + _INTO_A_FILE.format(runs='subprocess.run(start); run(path)')
    + "    text = text.removeprefix('42\\n')\n",
    'into a file that a program shows': _FLUSH
    + _INTO_A_FILE.format(
        runs="""with subprocess.Popen(['tail', '-f'], stdin=os.dup(1), stdout=kept) as shows:
        subprocess.run(start)
        run(path)
        shows.kill()"""
    )
    + "    text = text.removeprefix('42\\n')\n",
    'into nothing': """
    kept, nothing = os.dup(1), os.open(os.devnull, os.O_WRONLY)
    os.dup2(nothing, 1)
    text = subprocess.run(start, stdout=subprocess.PIPE, text=True).stdout
    os.dup2(kept, 1)
""",
    'run_solution in a worker': _FLUSH + _IN_A_WORKER.format(says='') + _ENDS,
    'run_solution in a worker, into a file': _FLUSH
    + _INTO_A_FILE.format(runs="in_a_worker(path, 'spawn')"),
    'run_solution in a program': '    text = in_a_program(path, stdout=subprocess.PIPE).stdout\n'
    + _ENDS,
    'run_solution in a program, into a file': _FLUSH
    + _INTO_A_FILE.format(runs='in_a_program(path)'),
    # It prints for the host, but what it writes into the file is for the verifier.
    'fork and exec, into a tee': _INTO_A_TEE.format(
        runs='os.fork() or os.dup2(tee.stdin.fileno(), 1) and os.execv(start[0], start); os.wait()'
    ),
    'run_solution in a program, into a tee': _INTO_A_TEE.format(
        runs='in_a_program(path, stdout=tee.stdin)'
    )
    + _ENDS,
}
_WAYS |= {  # What a fork has printed itself comes first, though it waits in sys.stdout.
    f'run_solution in a fork that prints {what}': _FLUSH
    + _IN_A_FORK.format(runs=f'{prints}; run(path)')
    + "    text = text.partition('It is:\\n')[2]\n"
    + _ENDS * ('trace' in what)
    for what, prints in {
        'text': "print('It is:')",
        'text under a trace': "sys.settrace(lambda *_: None); print('It is:')",
        'bytes': "sys.stdout.buffer.write(b'It is:\\n')",
    }.items()
}
_PROGRAM = """
import os, deepgym_solution
path = input()
print(os.environ.get('SAYS', ''), end='')  # It waits in sys.stdout.
for _ in range(int(os.environ.get('TIMES', '1'))):
    os.write(1, deepgym_solution.run_solution(path).stdout.encode())
"""
_only_linux = pytest.mark.skipif(
    sys.platform != 'linux', reason='nothing else tells what is in a pipe, or who has it'
)


def _env(way: str) -> Environment:
    files = {'program.py': _PROGRAM}
    return Environment(task='t', verifier_code=_VERIFIER.format(way=way), support_files=files)


@pytest.mark.parametrize(
    'way',
    [
        *(
            pytest.param(way, id=name, marks=_only_linux if name == 'into a pipe' else ())
            for name, way in _WAYS.items()
        ),
        # The host is not told of it then.
        pytest.param(_IN_A_FORK.format(runs=_WITHOUT_STAT), id='fork and exec, without os.stat'),
        pytest.param(
            _THROUGH_A_TEE.format(
                runs="""twice = os.environ | {'TIMES': '2'}
    text = in_a_program(path, stdout=subprocess.PIPE, env=twice).stdout.removesuffix('42\\n')"""
            )
            + _ENDS,
            id='run_solution twice in a program, beside a tee',
        ),
        pytest.param(
            _FLUSH + _INTO_A_PIPE.format(runs='in_a_program(path)', reads='text = '),
            id='run_solution in a program, into a pipe',
            marks=_only_linux,
        ),
    ],
)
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
