"""An alarm of the verifier may go off at any moment of a call, a start or an end. What its handler
raises comes out as it is, and the next call finds a module that works."""

from __future__ import annotations

import errno
import functools
import os
import pkgutil
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from deepgym import solution_runtime as runtime

pytestmark = pytest.mark.skipif(sys.platform == 'win32', reason='no alarm there')
_only_linux = pytest.mark.skipif(sys.platform != 'linux', reason='no such call there')

_ANSWER = """
import os, time

LIMIT = 5
calls = 0

def count(seconds=0):
    global calls
    time.sleep(seconds)
    calls += 1
    return calls

def size(of):
    return len(of)

def end():
    os._exit(1)

class Named:
    def __init__(self, name):
        self.name = name

    def both(self, other):
        return self.name, other.name

if __name__ == '__main__':
    print('ran')
"""
_its_own = functools.partial(pytest.raises, TimeoutError, match='^by the verifier$')

RingsIn = Callable[..., None]


def _raises(signum: int, frame: object) -> None:
    raise TimeoutError('by the verifier')


def _drops_them(signum: int, frame: object) -> None:
    del signum, frame  # as many write it for a linter
    raise TimeoutError('by the verifier')


def _is_set_no_more(signum: int, frame: object) -> None:
    signal.signal(signum, signal.SIG_DFL)
    raise TimeoutError('by the verifier')


class _Handler:
    def __call__(self, signum: int, frame: object) -> None:
        del signum, frame
        raise TimeoutError('by the verifier')


def _refuses(*args: object, **options: object) -> None:
    raise OSError(errno.EAGAIN, 'too many processes')


def _cut_off(module: Any, error: type[BaseException] = TimeoutError) -> None:
    with pytest.raises(error, match='^by the verifier$'):
        signal.setitimer(signal.ITIMER_REAL, 0.3)
        module.count(60)


@pytest.fixture(autouse=True)
def handler(no_garbage_collection: None) -> Iterator[None]:
    """The verifier's for its alarm. A test may set another one."""
    before = signal.signal(signal.SIGALRM, _raises)
    yield
    signal.setitimer(signal.ITIMER_REAL, 0)
    signal.signal(signal.SIGALRM, before)


@pytest.fixture
def answer(tmp_path: Path) -> str:
    (path := tmp_path / 'answer.py').write_text(_ANSWER)
    return str(path)


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> list[subprocess.Popen]:
    """The processes of the answer that were started so far."""
    procs, popen = [], runtime._popen

    def noted(*args: object, **options: object) -> subprocess.Popen:
        procs.append(popen(*args, **options))
        return procs[-1]

    monkeypatch.setattr(runtime, '_popen', noted)
    return procs


@pytest.fixture
def rings_in(monkeypatch: pytest.MonkeyPatch) -> RingsIn:
    """Let the alarm go off as that function, of the runtime if it names no other place, is called
    the next time, or once it is *done*."""

    def patch(function: str, *, done: bool = False) -> None:
        place, _, name = function.rpartition('.')
        where = pkgutil.resolve_name(place) if place else runtime
        real = getattr(where, name)

        def rings(*args: object, **options: object) -> object:
            monkeypatch.setattr(where, name, real)
            gives = real(*args, **options) if done else None
            signal.raise_signal(signal.SIGALRM)
            return gives if done else real(*args, **options)

        monkeypatch.setattr(where, name, rings)

    return patch


class _NoExceptionError(BaseException):
    """As that of pytest-timeout is, so that no ``except Exception`` keeps it."""


@pytest.mark.parametrize('error', [TimeoutError, _NoExceptionError])
def test_a_call_that_is_cut_off_takes_nothing_from_the_next_one(
    answer: str, started: list[subprocess.Popen], error: type[BaseException]
) -> None:
    def rings(signum: int, frame: object) -> None:
        raise error('by the verifier')

    signal.signal(signal.SIGALRM, rings)
    module = runtime.load_solution(answer)
    assert (module.count(), module.count()) == (1, 2)
    _cut_off(module, error)
    # It is there again before the verifier sets its alarm for the next call.
    assert len(started) == 2 and started[0].returncode is not None
    assert (module.count(), module.count(), len(started)) == (1, 2, 2)


@pytest.mark.parametrize(
    'ends', [signal.default_int_handler, lambda *_: sys.exit(1)], ids=['Ctrl-C', 'its own exit']
)
def test_who_ends_the_verifier_does_not_wait_until_the_module_is_there_again(
    answer: str, started: list[subprocess.Popen], ends: Callable[[int, object], None]
) -> None:
    signal.signal(signal.SIGALRM, ends)
    module = runtime.load_solution(answer)
    module.count()
    with pytest.raises((KeyboardInterrupt, SystemExit)):
        signal.setitimer(signal.ITIMER_REAL, 0.3)
        module.count(60)
    assert len(started) == 1 and started[0].returncode is not None
    assert (module.count(), len(started)) == (1, 2)


def test_an_alarm_just_before_a_call_leaves_the_module_as_it_is(
    answer: str, started: list[subprocess.Popen], rings_in: RingsIn
) -> None:
    module = runtime.load_solution(answer)
    module.count()
    rings_in('_call_timeout')
    with _its_own():
        module.count()
    assert (module.count(), len(started)) == (2, 1)


def test_the_alarm_comes_out_also_if_the_module_can_not_start_again(
    answer: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = runtime.load_solution(answer)
    with monkeypatch.context() as full:
        full.setattr(runtime, '_popen', _refuses)
        _cut_off(module)
        with pytest.raises(runtime.SolutionError, match='could not start the solution again'):
            module.count()
    assert (module.count(), module.count()) == (1, 2)


@pytest.mark.parametrize(
    'moment',
    [
        '_spent',
        '_end_unheld',
        '_scratch_dir',
        '_watch_group',
        '_may_yet_start',  # before it has reported in
        '_note_report',  # before it is told to load the answer
        '_announce',
        '_decode',
        '_call_timeout',  # before it is asked
    ],
)
def test_it_may_go_off_while_a_module_is_started_again(
    answer: str, rings_in: RingsIn, moment: str
) -> None:
    module = runtime.load_solution(answer)
    with pytest.raises(runtime.SolutionError):
        module.end()
    rings_in(moment)
    with _its_own():
        module.count()
    assert (module.count(), module.count()) == (1, 2)


def test_it_may_go_off_while_a_big_argument_is_sent(answer: str, rings_in: RingsIn) -> None:
    module = runtime.load_solution(answer)
    rings_in('os.write', done=True)
    with _its_own():
        module.size('x' * 2**20)
    assert (module.count(), module.count()) == (1, 2)


@pytest.mark.parametrize('moment', ['_kill_group', 'subprocess.Popen.wait', '_wait_for_the_rest'])
def test_it_may_go_off_while_a_module_ends(answer: str, rings_in: RingsIn, moment: str) -> None:
    module = runtime.load_solution(answer)
    rings_in(moment)
    with _its_own():
        module.end()
    assert (module.count(), module.count()) == (1, 2)


@pytest.mark.parametrize(
    'moment',
    [
        '_fill_standard_files',
        '_output_file',
        '_launch_argv',
        'os.write',  # of its input
        '_watch_group',
        '_await_start',
        '_announce',
        pytest.param('os.pidfd_open', marks=_only_linux),
        '_kill_group',
        '_wait_for_the_rest',
        '_captured',
    ],
)
def test_it_may_go_off_while_a_script_starts_or_ends(
    answer: str, rings_in: RingsIn, moment: str
) -> None:
    runtime.run_solution(answer, input='1')
    rings_in(moment)
    with _its_own():
        runtime.run_solution(answer, input='1')
    assert runtime.run_solution(answer, input='1').stdout == 'ran\n'


def _opens_a_port(path: str) -> None:
    with socket.socket() as listener:  # Nobody can reach it, so its thread ends at once.
        runtime._relay(listener, socket.socket)


@pytest.mark.parametrize(
    ('runs', 'gives'),
    [
        (lambda path: runtime.run_solution(path, input='1' * 10**6).stdout, 'ran\n'),
        (lambda path: runtime.load_solution(path).count(), 1),
        (_opens_a_port, None),
    ],
    ids=['a script', 'a module', 'a port'],
)
def test_it_may_go_off_as_a_thread_starts(
    answer: str, rings_in: RingsIn, runs: Callable[[str], object], gives: object
) -> None:
    rings_in('_thread.start_new_thread', done=True)
    with _its_own():
        runs(answer)
    assert runs(answer) == gives


def test_the_thread_of_a_module_whose_start_was_cut_off_ends_quietly() -> None:
    with open(os.devnull, 'rb') as closed:
        pass
    runtime._Runner._read(SimpleNamespace(stdout=closed), runtime._Replies())


def test_it_may_go_off_while_the_names_of_a_module_are_read(answer: str, rings_in: RingsIn) -> None:
    module = runtime.load_solution(answer)
    rings_in('_call_timeout')
    with _its_own():
        runtime.solution_namespace(module)
    assert runtime.solution_namespace(module)['LIMIT'] == 5


def test_it_may_go_off_while_an_error_of_the_answer_is_read(answer: str, rings_in: RingsIn) -> None:
    module = runtime.load_solution(answer)
    rings_in('_marked')
    with _its_own():
        module.count('no number')
    with pytest.raises(TypeError):
        module.count('no number')


def test_the_host_learns_that_the_answer_ran_after_an_alarm_just_before(
    answer: str, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """It takes a run that ends without a verdict for a failure of the machine otherwise."""
    rings = [lambda: signal.raise_signal(signal.SIGALRM)]
    stdout = SimpleNamespace(flush=lambda: rings.pop()() if rings else None)
    monkeypatch.setattr(sys, '__stdout__', stdout)
    monkeypatch.setenv('DEEPGYM_CONSULTED', 'the-mark')
    monkeypatch.setenv('DEEPGYM_STDOUT', runtime._leads_to())
    with _its_own():
        runtime.run_solution(answer)
    runtime.run_solution(answer)
    assert 'the-mark' in capfd.readouterr().out


def test_an_object_from_before_never_passes_for_one_of_now(answer: str) -> None:
    module, another = runtime.load_solution(answer), runtime.load_solution(answer)
    before, elsewhere = module.Named('before'), another.Named('elsewhere')
    _cut_off(module)
    now = module.Named('now')
    assert now.both(now) == ('now', 'now')
    for gone in (before, elsewhere):
        with pytest.raises(ReferenceError) as caught:
            now.both(gone)
        assert isinstance(caught.value, runtime.SolutionError)
    with pytest.raises(ReferenceError):
        before.both(now)


def test_a_handler_may_call_the_module_that_its_own_thread_starts_again(
    answer: str, rings_in: RingsIn
) -> None:
    said = []
    signal.signal(signal.SIGALRM, lambda *_: said.append(module.count()))
    module = runtime.load_solution(answer)
    with pytest.raises(runtime.SolutionError):
        module.end()
    rings_in('_may_yet_start')
    assert (module.count(), module.count(), said) == (1, 2, [1])


def test_a_handler_may_call_the_module_that_its_own_thread_ends(
    answer: str, rings_in: RingsIn
) -> None:
    said = []
    signal.signal(signal.SIGALRM, lambda *_: said.append(module.count()))
    module = runtime.load_solution(answer)
    rings_in('_wait_for_the_rest')
    with pytest.raises(runtime.SolutionError):
        module.end()
    assert (module.count(), said) == (2, [1])


@pytest.mark.parametrize(('size', 'counts'), [(1, 2), (2**20, 1)], ids=['small', 'big'])
def test_a_handler_may_call_the_module_to_which_its_own_thread_sends(
    answer: str, rings_in: RingsIn, size: int, counts: int
) -> None:
    """Of a big argument only a part has gone out by then, so another module has to answer."""
    said = []
    signal.signal(signal.SIGALRM, lambda *_: said.append(module.count()))
    module = runtime.load_solution(answer)
    module.count()
    rings_in('os.write', done=True)
    assert (module.size('x' * size), said) == (size, [counts])
    assert module.count() == counts + 1


def test_a_handler_that_takes_long_does_not_make_a_wait_endless() -> None:
    signal.signal(signal.SIGALRM, lambda *_: time.sleep(0.4))
    replies = runtime._Replies()
    late = threading.Timer(10, replies.put, ['too late'])
    late.start()
    start = time.monotonic()
    signal.setitimer(signal.ITIMER_REAL, 0.1)
    with pytest.raises(IndexError):
        replies.get(0.3)
    late.cancel()
    assert 0.3 <= time.monotonic() - start < 9


def test_replies_that_come_at_once_are_all_there() -> None:
    replies = runtime._Replies()
    for line in ('one', 'two', None):
        replies.put(line)
    assert [replies.get(0) for _ in range(3)] == ['one', 'two', None]


@pytest.mark.parametrize(
    'takes',
    [
        _is_set_no_more,
        lambda *both: _is_set_no_more(*both),
        _drops_them,
        functools.partial(_drops_them),
        _Handler(),
        _Handler().__call__,
    ],
    ids=['two', 'any', 'dropped', 'partial', 'object', 'method'],
)
def test_what_a_handler_raises_is_told_from_an_error_of_the_system(
    takes: Callable[[int, object], None],
) -> None:
    before = signal.signal(signal.SIGUSR1, takes)  # An alarm is not the only signal.
    try:
        with _its_own():
            runtime._ask(lambda: signal.raise_signal(signal.SIGUSR1))
    finally:
        signal.signal(signal.SIGUSR1, before)
    assert runtime._ask(lambda: os.stat('/no/such/file')) is None
    assert runtime._ask(lambda: _refuses(0, None)) is None  # a call like any other
