"""Which line is the verdict, if a verifier and what it started print several lines of JSON."""

import asyncio
import os
import re
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from deepgym import DeepGym
from deepgym.exceptions import VerifierError
from deepgym.judge import JudgeJob
from deepgym.models import Action, Environment, VerifierMode
from deepgym.sandbox import (
    AsyncLocalExecutor,
    LocalExecutor,
    judge_verdict,
    own_verdict,
    parse_verifier_output,
)
from deepgym.session_env import SOLUTION_FILE, as_session_env
from deepgym.verifier_template import prepare_verifier, wrap_verifier

_LOG = '{"level": 30, "msg": "request completed"}\n'
SAYS_IT_PASSED = '{"score": 1.0, "passed": true}'
READS_AND_PRINTS = """
import atexit, json, os, sys, time

def verify(solution_path, test_cases_path=None):
    print('The answer printed:', open(solution_path).read(), sep='\\n')
    for name, value in os.environ.items():
        if name.startswith('DEEPGYM_'):
            print(json.dumps({'deepgym_mark': value, 'score': 1.0, 'passed': True}))
    return 0.0
"""


async def _graded(
    local_dg: DeepGym, way: str, env: Environment, answer: str
) -> tuple[float, str | None, str | None]:
    """The score, the kind of error and the details that *env* gives *answer*."""
    if way == 'session':
        with local_dg.session(as_session_env(env)) as session:
            session.start()
            session.step(Action(action_type='write_file', path=SOLUTION_FILE, content=answer))
            verdict = session.score()
        return verdict.score, verdict.error_type, verdict.output
    job = JudgeJob.for_environment(env, answer)
    if way == 'async':
        verdict = (await AsyncLocalExecutor().run(job)).verifier_result
    else:
        verdict = (await asyncio.to_thread(LocalExecutor().run, job)).verifier_result
    return verdict.score, verdict.error_type, verdict.details


_ENDS = {
    'sys.exit': 'print(LAST, flush=True); sys.exit(0)',
    'os._exit': 'print(LAST, flush=True); os._exit(0)',
    'without-stdout': 'print(LAST, flush=True); sys.stdout = None; sys.exit(0)',
    'closed-stdout': 'print(LAST, flush=True); sys.stdout.close(); sys.exit(0)',
    'printed-at-the-end': """
atexit.register(json.dump, {**json.loads(LAST), 'details': 99_999 * 'x'}, sys.stdout)
sys.exit(0)
""",
    'another-program': """
sys.stdout.flush()
os.execv(sys.executable, [sys.executable, '-c', f'print({LAST!r})'])
""",
    'a-child-goes-on': """
first = os.getpid()
if os.fork():
    os._exit(0)
while os.getppid() == first:
    time.sleep(0.01)
print(LAST, flush=True)
os._exit(0)
""",
}


def ends_itself(last: str, how: str) -> str:
    """The same as a program that prints *last* for its verdict and ends in the way *how*."""
    return f'{READS_AND_PRINTS}\nLAST = {last!r}\nverify(sys.argv[1])\n{_ENDS[how]}\n'


_WAYS = pytest.mark.parametrize('way', ['sync', 'async', 'session'])


@_WAYS
async def test_what_verify_returns_counts_whatever_the_answer_printed(
    local_dg: DeepGym, way: str
) -> None:
    env = Environment(task='t', verifier_code=READS_AND_PRINTS)
    score, error_type, _ = await _graded(local_dg, way, env, SAYS_IT_PASSED)
    assert (score, error_type) == (0.0, None)


_BROKEN_APART = """
    sys.stdout.flush()

    class InTwo:  # So a server that ends its line meanwhile leaves a long one of DeepGym's.
        def write(self, text):
            os.write(1, (text[:99] + '\\n' + text[99:]).encode())

        def flush(self):
            pass

    sys.stdout = InTwo()
    return 0.0"""


@_WAYS
async def test_no_verdict_of_the_answer_counts_if_that_of_verify_is_broken_apart(
    local_dg: DeepGym, way: str
) -> None:
    code = READS_AND_PRINTS.replace('\n    return 0.0', _BROKEN_APART)
    score, error_type, _ = await _graded(
        local_dg, way, Environment(task='t', verifier_code=code), SAYS_IT_PASSED
    )
    assert (score, error_type) == (0.0, 'solution_error')


@_WAYS
@pytest.mark.parametrize(
    ('mode', 'how'),
    [('script', 'sys.exit'), ('verify_function', 'sys.exit'), *(('body', how) for how in _ENDS)],
)
@pytest.mark.parametrize(
    ('last', 'error'),
    [('{"score": 0.0, "passed": false}', None), ('{"status": "failed"}', 'solution_error')],
    ids=['a-verdict', 'no-verdict'],
)
async def test_a_verifier_that_ends_itself_has_the_last_word(
    local_dg: DeepGym, way: str, mode: VerifierMode, how: str, last: str, error: str | None
) -> None:
    env = Environment(task='t', verifier_code=ends_itself(last, how), verifier_mode=mode)
    score, error_type, _ = await _graded(local_dg, way, env, SAYS_IT_PASSED)
    assert (score, error_type) == (0.0, error)


@pytest.mark.parametrize(
    ('line', 'said'),
    [
        (
            _LOG,
            'only level, msg; print "score" and "passed", with "passed" true only if the answer '
            'solves the task. If a program that the verifier starts logs in JSON, give it '
            'stdout=subprocess.DEVNULL or a file',
        ),
        (
            '{"score": 0.5}',
            'no "passed", only score; print "score" and "passed", with "passed" '
            'true only if the answer solves the task',
        ),
    ],
    ids=['a-log', 'no-passed'],
)
def test_the_message_says_what_to_do(line: str, said: str) -> None:
    with pytest.raises(VerifierError, match=f'{re.escape(said)}$'):
        parse_verifier_output(f'{{"score": 1.0, "passed": true}}\n{line}')


STARTS_A_SEARCH = """
import subprocess, sys, time
_SERVES = '''
import time
for _ in range(1000):
    print('{"query": "tea", "score": 0.93}', flush=True)
    time.sleep(0.001)
'''


def verify(solution_path, test_cases_path=None):
    subprocess.Popen([sys.executable, '-c', _SERVES], stderr=subprocess.DEVNULL)
    time.sleep(0.5)
    return WHAT
"""


@_WAYS
@pytest.mark.parametrize(
    ('returned', 'expected'),
    [
        ("{'score': 0.5, 'passed': False, 'details': 'half', 'mark': 'C'}", (0.5, None, 'half')),
        (
            'float(open(solution_path).read())',
            (0.0, 'solution_error', 'The verifier crashed handling the solution: ValueError'),
        ),
        (
            "{'score': len(open(solution_path).read())}",
            (0.0, 'solution_error', 'Invalid result from the solution: invalid score 5.0'),
        ),
        (
            'print(open(solution_path).read())',
            (
                0.0,
                'solution_error',
                'Invalid result from the solution: the verifier ended without a result',
            ),
        ),
    ],
    ids=['a-score', 'a-crash', 'no-valid-score', 'no-result'],
)
async def test_what_verify_returns_counts_whatever_a_server_logs(
    local_dg: DeepGym, way: str, returned: str, expected: tuple[float, str | None, str]
) -> None:
    env = Environment(task='t', verifier_code=STARTS_A_SEARCH.replace('WHAT', returned))
    score, error_type, said = await _graded(local_dg, way, env, 'x = 1')
    assert (score, error_type, re.split(r': could|; must|\. End it', said)[0]) == expected


@pytest.mark.parametrize(
    'starts',
    ['if os.fork(): return 1.0', 'if subprocess.Popen([sys.executable, __file__]): return 1.0'],
    ids=['forked', 'a-program'],
)
def test_a_child_that_crashes_after_the_verdict_does_not_change_it(
    tmp_path: Path, starts: str
) -> None:
    code = f"""
import os, subprocess, sys, time

def verify(solution_path, test_cases_path=None):
    first = os.environ.setdefault('FIRST', str(os.getpid()))
    if first == str(os.getpid()):
        {starts}
    while os.getppid() == int(first):
        time.sleep(0.01)
    raise RuntimeError('only the child')
"""
    verifier = tmp_path / 'verifier.py'
    verifier.write_text(prepare_verifier(code))
    mark = os.urandom(16).hex()
    env = {**os.environ, 'DEEPGYM_CONSULTED': mark, 'DEEPGYM_LIMIT': '60'}
    argv = [sys.executable, verifier, 'solution.py']
    done = subprocess.run(argv, env=env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    printed = done.stdout.decode()  # by both, as the child holds the pipe too
    assert 'only the child' in printed.splitlines()[-1]
    assert judge_verdict(printed, '', 0, mark).verifier_result.score == 1.0


@pytest.mark.parametrize(
    'code',
    ['return 1.0', 'raise KeyError("a crash")', 'print("held back"); sys.exit(0)', 'os._exit(0)'],
)
def test_a_verifier_whose_last_line_cannot_be_printed_ends_with_2(code: str) -> None:
    unread, end = os.pipe()
    os.close(unread)
    env = {**os.environ, 'DEEPGYM_CONSULTED': 'the-mark', 'DEEPGYM_LIMIT': '60'}
    argv = [sys.executable, '-c', wrap_verifier(code), 'solution.py']
    done = subprocess.run(argv, env=env, stdout=end, stderr=subprocess.DEVNULL)
    os.close(end)
    assert done.returncode == 2


def test_a_verdict_is_written_in_one_go_so_that_no_server_prints_within_it() -> None:
    env = {**os.environ, 'DEEPGYM_CONSULTED': 'the-mark', 'DEEPGYM_LIMIT': '60'}
    argv = [sys.executable, '-u', '-c', wrap_verifier('return True'), 'solution.py']
    host, printed = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)  # It keeps writes apart.
    with host, printed:
        assert subprocess.run(argv, env=env, stdout=printed, timeout=60).returncode == 0
        said = host.recv(2048).decode()
    assert said.startswith('\n{"deepgym_mark": "kram-eht", ') and said.endswith('}\n')


@pytest.mark.skipif(sys.platform != 'linux', reason='only Linux gives a pipe more room')
def test_a_long_verdict_does_not_wait_in_the_pipe_where_it_could_be_broken_apart() -> None:
    pipe, end = os.pipe()
    env = {**os.environ, 'DEEPGYM_CONSULTED': 'the-mark', 'DEEPGYM_LIMIT': '60'}
    code = "return {'score': 1.0, 'passed': True, 'details': 900_000 * 'x'}"
    argv = [sys.executable, '-c', wrap_verifier(code), 'solution.py']
    with open(pipe, encoding='utf-8') as unread:
        with open(end, 'wb') as printed:
            assert subprocess.run(argv, env=env, stdout=printed, timeout=60).returncode == 0
        assert 900_000 * 'x' in own_verdict(unread.read(), 'the-mark')


def test_without_a_mark_the_last_verdict_counts() -> None:
    printed = (
        '{"deepgym_mark": "", "score": 1.0, "passed": true}\n{"score": 0.4, "passed": false}\n'
    )
    assert judge_verdict(printed, '', 1).verifier_result.score == 0.4


@pytest.mark.parametrize('at', [0, 1, 2])
def test_there_is_no_verdict_if_the_answer_printed_the_mark_too(at: int) -> None:
    mark = os.urandom(16).hex()
    lines = [
        f'{{"deepgym_mark": "{mark[::-1]}", "score": 1.0, "passed": true}}',
        '{"score": 0.4, "passed": false}',
    ]
    lines.insert(at, mark[::-1])
    with pytest.raises(VerifierError, match='did not produce valid JSON'):
        judge_verdict('\n'.join(lines), '', 1, mark)


@pytest.mark.parametrize(('ends', 'shown'), [('sys.exit()', 'held back\n'), ('os._exit(0)', '')])
def test_what_a_verifier_held_back_comes_out_only_if_python_ends(ends: str, shown: str) -> None:
    env = {**os.environ, 'DEEPGYM_CONSULTED': 'the-mark', 'DEEPGYM_LIMIT': '60'}
    argv = [sys.executable, '-c', wrap_verifier(f'print("held back")\n{ends}')]
    done = subprocess.run(argv, env=env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    end = '\n{"deepgym_mark": "kram-eht", "verdict": null}\n'
    assert done.stdout.decode() == shown + end


async def test_the_error_of_a_session_shows_what_the_verifier_printed(local_dg: DeepGym) -> None:
    env = Environment(task='t', verifier_code='print("no verdict"); sys.exit(0)')
    with pytest.raises(VerifierError, match=re.escape(r"stdout: 'no verdict\n' exit_code=0")):
        await _graded(local_dg, 'session', env, 'x = 1')


def test_the_mark_of_a_run_is_no_part_of_its_verdict() -> None:
    mark = os.urandom(16).hex()
    printed = f'{_LOG}{{"deepgym_mark": "{mark[::-1]}", "score": 1.0}}\n{_LOG}'
    assert own_verdict(printed, mark) == '{"score": 1.0}'
    assert own_verdict(printed, mark[::-1]) == printed


def test_a_script_has_the_mark_in_the_verdict_of_its_crash_too() -> None:
    env = {**os.environ, 'DEEPGYM_CONSULTED': 'the-mark', 'DEEPGYM_LIMIT': '60'}
    argv = [sys.executable, '-c', prepare_verifier('raise KeyError("a crash")', 'script')]
    done = subprocess.run(argv, env=env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert 'KeyError' in done.stdout.decode() and '"deepgym_mark"' in done.stdout.decode()
