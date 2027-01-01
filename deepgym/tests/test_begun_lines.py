"""A line that the verifier has begun ends before the answer prints there. DeepGym's own line for
the host would end it too, and a verifier may look for the answer on a line of its own. What it
prints behind such a line counts if it is a verdict of its own, and not if the answer said it."""

from __future__ import annotations

import itertools

import pytest

from deepgym import Action, DeepGym, MultiTurnEnvironment
from deepgym.models import Environment
from tests.test_what_an_answer_prints import (
    _FLUSH,
    _IN_A_FORK,
    _IN_A_TERMINAL,
    _IN_A_WORKER,
    _INTO_A_FILE,
    _INTO_A_PIPE,
    _INTO_A_PIPE_READ_BY_A_FORK,
    _INTO_A_PROGRAM,
    _OWN_STDOUT_AWAY,
    _READS_A_TERMINAL,
    _VERIFIER,
    _WAYS,
    _env,
)

_INTO_A_FILE_ONLY_WRITTEN = """
    kept, name = os.dup(1), os.path.join(tempfile.mkdtemp(), 'out')
    with open(name, 'w') as file:
        os.dup2(file.fileno(), 1)
    {runs}
    os.dup2(kept, 1)
    with open(name) as file:
        text = file.read()
"""
_INTO_A_PIPE_READ_AT_ONCE = """
    kept, (reads_own, writes_own), parts = os.dup(1), os.pipe(), []
    os.dup2(writes_own, 1)
    os.close(writes_own)
    reader = threading.Thread(target=lambda: parts.append(open(reads_own).read()))
    reader.start()
    {runs}
    os.dup2(kept, 1)
    reader.join()
    text = parts[0]
"""
_INTO_A_TERMINAL = f"""
    kept, (terminal, writes_own) = os.dup(1), pty.openpty()
    os.dup2(writes_own, 1)
    os.close(writes_own)
    {{runs}}
    os.dup2(kept, 1)
{_READS_A_TERMINAL}
"""
_PLACES = [
    _INTO_A_FILE,
    _INTO_A_FILE_ONLY_WRITTEN,
    _INTO_A_PIPE.replace('{reads}', 'text = '),
    # Without the flush, DeepGym's own can put that text there again right before it looks.
    _FLUSH + _INTO_A_PIPE_READ_AT_ONCE,
    _FLUSH + _INTO_A_PIPE_READ_BY_A_FORK,
    _INTO_A_PROGRAM,
    _INTO_A_TERMINAL,
]
_UNDER_A_TRACE = "sys.settrace(lambda *_: None); print('It is', end=' ')"
_BEGINS = {
    'print': "print('It is', end=' ')",
    'os.write': "os.write(1, b'It is '); time.sleep(0.1)",  # Somebody may read it by then.
    'a program': "subprocess.run(['printf', 'It is '])",
}
_APPENDS = (  # Nothing waits in sys.stdout then: DeepGym would write that there first.
    'sys.stdout.flush(); '
    + _BEGINS['os.write']
    + '; os.dup2(os.open(name, os.O_RDWR | os.O_APPEND), 1)'
)
_SAYS = "env=os.environ | {'SAYS': 'It is '}"
_STARTS = {
    'subprocess': 'subprocess.run(start)',
    'run_solution': 'run(path)',
    'a fork': 'os.fork() or os.execv(start[0], start); os.wait()',
    'a program that begins one too': f'in_a_program(path, {_SAYS})',
    'a fork that prints too': "os.fork() or (print('That is'), run(path), sys.exit()); os.wait()",
    'one while os.listdir is replaced': """
    from unittest import mock
    with mock.patch('os.listdir', side_effect=RuntimeError):
        subprocess.run(start)
""",
}
_BOTH = [*_STARTS.values()][:2]
_THEIRS = [  # A worker and a program begin the line themselves. Nobody sees that.
    _IN_A_WORKER.format(says='It is '),
    f'    text = in_a_program(path, stdout=subprocess.PIPE, {_SAYS}).stdout\n',
    f"""
    terminal, writes = pty.openpty()
    in_a_program(path, stdout=writes, {_SAYS})
    os.close(writes)
{_READS_A_TERMINAL}
""",
]
_A_FORK_INTO_A_FILE = """
    name = os.path.join(tempfile.mkdtemp(), 'out')
    if not (child := os.fork()):
        os.dup2(os.open(name, os.O_WRONLY | os.O_CREAT), 1)
        {runs}
        os._exit(0)
    os.waitpid(child, 0)
    with open(name) as file:
        text = file.read()
"""


@pytest.mark.parametrize(
    ('place', 'begins', 'starts'),
    [
        *itertools.product(_PLACES, [_BEGINS['os.write']], _BOTH),
        *itertools.product([_INTO_A_FILE_ONLY_WRITTEN], [_APPENDS], _BOTH),
        *itertools.product([_INTO_A_FILE], _BEGINS.values(), _STARTS.values()),
        *itertools.product([_IN_A_FORK, _IN_A_TERMINAL], [_BEGINS['print'], _UNDER_A_TRACE], _BOTH),
        *itertools.product([_A_FORK_INTO_A_FILE], [_BEGINS['os.write']], _BOTH),
    ],
)
def test_a_verifier_finds_the_answer_on_a_line_of_its_own(
    local_dg: DeepGym, place: str, begins: str, starts: str
) -> None:
    # The crash guard has told the host already in the second, so the runtime alone ends the line.
    way = '    open(path).close()\n' * (starts == 'run(path)')
    _finds(local_dg, way + place.format(runs=f'{begins}; {starts}'))


@pytest.mark.parametrize('way', _THEIRS, ids=['a worker', 'a program', 'a program, a terminal'])
def test_nor_has_it_to_look_behind_what_another_process_began(local_dg: DeepGym, way: str) -> None:
    _finds(local_dg, _FLUSH + way)


def _finds(dg: DeepGym, way: str) -> None:
    """Check that the answer's output is the last line of what a verifier reads in this *way*."""
    env = _env(way + "    text = text.splitlines()[-1] + '\\n'\n")
    assert [dg.run(env, f'print({n})').score for n in (42, 41)] == [1.0, 0.0]


def _script(way: str, begins: str, ends: str) -> Environment:
    """A verifier that prints something, starts the answer in one *way*, and prints a verdict."""
    code = _VERIFIER[: _VERIFIER.index('def verify')].format(way=way)
    code += f"""
yes, no = '{{"score": 1, "passed": true}}', '{{"score": 0, "passed": false}}'
{begins}
text = printed_by(sys.argv[1])
{ends}
"""
    return Environment(task='t', verifier_code=code, verifier_mode='script')


@pytest.mark.parametrize('says', ["print('', verdict)", 'os.write(1, verdict.encode())'])
@pytest.mark.parametrize(
    ('way', 'begins'),
    [
        *itertools.product(_OWN_STDOUT_AWAY, ['', 'print(no)']),
        # The host is told of that right away. The runtime tells it once more as it starts it.
        ('run_solution, into a file', "print('It is', end=' '); open(sys.argv[1]).close()"),
    ],
)
def test_a_verdict_behind_a_text_of_the_verifiers_counts(
    local_dg: DeepGym, way: str, begins: str, says: str
) -> None:
    """That text has gone where the verifier's stdout led meanwhile, and its line has ended there,
    as if DeepGym's line for the host had come behind it."""
    begins += "\nprint('The verdict is', end=' ')"
    ends = f"verdict = yes if text.splitlines()[-1:] == ['42'] else no\n{says}"
    env = _script(_OWN_STDOUT_AWAY[way], begins, ends)
    assert [local_dg.run(env, f'print({n})').score for n in (42, 41)] == [1.0, 0.0]


@pytest.mark.parametrize('way', ['fork and exec', 'run_solution in a fork', *_OWN_STDOUT_AWAY])
def test_the_words_of_an_answer_are_no_verdict(local_dg: DeepGym, way: str) -> None:
    """The verifier prints them behind a text of its own, which has not ended."""
    env = _script(_WAYS[way], "print(no); print('It said:', end=' ', flush=True)", 'print(text)')
    assert local_dg.run(env, """print('{"score": 1, "passed": true}')""").score == 0.0


def _score(dg: DeepGym, env: Environment, told: str, in_a_session: bool) -> float:
    """The score of an answer that has the mark of its run in the words that it writes."""
    says = f"""
import os, __main__
mark = __main__._dg_told['DEEPGYM_CONSULTED']
os.write(1, {told!r}.format(mark=mark, own=mark[::-1]).encode())
"""
    if not in_a_session:
        return dg.run(env, says).score
    code = env.verifier_code.replace('sys.argv[1]', '"answer.py"')
    writes = Action(action_type='write_file', path='answer.py', content=says)
    steps = MultiTurnEnvironment(task='t', step_verifier_code=code, final_verifier_code='')
    with dg.session(steps) as session:
        session.start()
        return session.step(writes).reward


@pytest.mark.parametrize('in_a_session', [False, True])
@pytest.mark.parametrize('told', ['{mark}:past', '\n{mark}\n', '\n{mark}:start\n'])
def test_nor_are_they_with_what_tells_the_host_in_them(
    local_dg: DeepGym, told: str, in_a_session: bool
) -> None:
    """The host cuts that out of what was printed, but not out of the answer's words: this verifier
    has found no verdict there."""
    way = _IN_A_FORK.format(runs='runpy.run_path(path)')
    ends = """print('refused' if '"score"' in text else text)"""
    env = _script(way, 'print(no, flush=True); open(sys.argv[1]).close()', ends)
    says = f'{{{{"sco{told}re": 1, "passed": true}}}}'
    assert _score(local_dg, env, says, in_a_session) == 0.0


@pytest.mark.parametrize('in_a_session', [False, True])
def test_a_run_keeps_its_0_if_they_end_it_too(local_dg: DeepGym, in_a_session: bool) -> None:
    """DeepGym's own line for that is there twice then, so it was the answer."""
    env = _script(_IN_A_FORK.format(runs='runpy.run_path(path)'), 'print(no)', 'print(text)')
    assert _score(local_dg, env, '\n{own}\n', in_a_session) == 0.0
