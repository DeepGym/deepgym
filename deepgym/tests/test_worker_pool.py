"""A pool that Ctrl-C does not wait for."""

from __future__ import annotations

import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from pathlib import Path

import pytest

import deepgym
from deepgym.process_groups import Runs
from deepgym.sandboxes import open_now
from deepgym.worker_pool import WorkerPool, as_done, in_thread, result_of
from tests.test_screen_batch import screen

_WAIT = 30


def test_ctrl_c_ends_the_block_while_a_job_runs_and_starts_none_that_is_queued() -> None:
    runs, may_end, ran = threading.Event(), threading.Event(), []

    def job(number: int) -> None:
        ran.append(number)
        runs.set()
        assert may_end.wait(_WAIT)

    with pytest.raises(KeyboardInterrupt):
        with WorkerPool(1) as pool:
            jobs = [pool.submit(job, number) for number in range(3)]
            assert runs.wait(_WAIT)
            raise KeyboardInterrupt

    assert jobs[0].running() and [each.cancelled() for each in jobs] == [False, True, True]
    may_end.set()
    jobs[0].result(_WAIT)
    assert ran == [0]


@pytest.mark.parametrize('failed', [False, True])
def test_any_other_end_waits_for_all_as_before(failed: bool) -> None:
    ran = []
    with pytest.raises(ValueError) if failed else WorkerPool(1):
        with WorkerPool(1) as pool:
            for number in range(3):
                pool.submit(ran.append, number)
            if failed:
                raise ValueError
    assert ran == [0, 1, 2]


@pytest.fixture
def job(heeds_ctrl_c: None) -> Iterator[Callable[..., None]]:
    """One whose thread the system tells of a Ctrl-C, once the main thread waits. It goes on until
    the test is over, and nothing may wait for it."""
    test_is_over, job_is_over = threading.Event(), threading.Event()

    def run(*_: object) -> None:
        time.sleep(0.2)
        signal.pthread_kill(threading.get_ident(), signal.SIGINT)
        test_is_over.wait(_WAIT)
        job_is_over.set()

    yield run
    waited = job_is_over.is_set()
    test_is_over.set()
    assert not waited


@pytest.mark.parametrize('wait', ['as_done', 'result_of', 'map', 'in_thread', 'end of the block'])
def test_a_ctrl_c_that_another_thread_is_told_of_ends_each_wait(
    wait: str, job: Callable[..., None]
) -> None:
    """A wait without a time limit goes on until the job is over."""
    queued = []
    with pytest.raises(KeyboardInterrupt), WorkerPool(1) as pool:
        if wait == 'in_thread':
            in_thread(job)
        elif wait == 'map':
            pool.map(job, [None])
        future = pool.submit(job)
        queued.append(pool.submit(print))
        if wait == 'as_done':
            next(as_done([future]))
        elif wait == 'result_of':
            result_of(future)

    assert all(each.cancelled() for each in queued)


def test_the_wait_itself_ends_the_runs(
    job: Callable[..., None], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another Ctrl-C can come just as the block is left, which then ends nothing."""
    ended = []
    monkeypatch.setattr(open_now, 'end', ended.append)
    monkeypatch.setattr(WorkerPool, '__exit__', lambda *_: None)
    with pytest.raises(KeyboardInterrupt), WorkerPool(1) as pool:
        result_of(pool.submit(job))

    assert ended == [pool._runs]


def test_a_program_that_starts_while_a_pool_ends_hears_the_next_ctrl_c(
    monkeypatch: pytest.MonkeyPatch, heeds_ctrl_c: None
) -> None:
    """The verifier of a run in another thread can be one."""
    hears, said = 'print(signal.getsignal(signal.SIGINT) is signal.default_int_handler)', []

    def end(_: Runs) -> None:
        said.append(subprocess.check_output([sys.executable, '-c', f'import signal; {hears}']))

    monkeypatch.setattr(open_now, 'end', end)
    with pytest.raises(KeyboardInterrupt), WorkerPool(1):
        raise KeyboardInterrupt

    assert said == [b'True\n']


def test_it_ends_a_screen_that_grades_a_start_state(job: Callable[..., None]) -> None:
    attempts = []
    with pytest.raises(KeyboardInterrupt):
        screen(['a'], attempts.append, concurrency=1, grade_start=job)

    assert not attempts


@pytest.mark.parametrize('waits_for', ['a deletion', 'a start'])
def test_another_one_ends_the_deletion_of_sandboxes(
    monkeypatch: pytest.MonkeyPatch, waits_for: str, job: Callable[..., None]
) -> None:
    monkeypatch.setattr(open_now, '_STARTS_S', 10 * _WAIT)
    starts = threading.Event()

    class Box:
        delete = staticmethod(job)

    def start() -> None:
        with open_now.starting():
            starts.set()
            job()

    box = Box()
    with pytest.raises(KeyboardInterrupt), WorkerPool(1) as pool:
        if waits_for == 'a deletion':
            open_now.add(box)
        else:
            pool.submit(start)
            assert starts.wait(_WAIT)
        open_now.delete_all()


def test_a_call_in_a_thread_gives_what_it_gives_here() -> None:
    noted_here = ContextVar('noted_here')
    noted_here.set('yes')

    assert in_thread(noted_here.get) == 'yes'
    assert in_thread(threading.current_thread) is not threading.current_thread()
    with pytest.raises(ValueError, match='bad'):
        in_thread(int, 'bad')


def test_map_keeps_the_order_and_starts_none_after_an_error() -> None:
    ran = []

    def job(number: int, name: str) -> str:
        ran.append(number)
        if name == 'bad':
            raise ValueError(name)
        time.sleep(0.1 / number)
        return f'{number}{name}'

    with WorkerPool(3) as pool:
        assert pool.map(job, (1, 2, 3), 'abc') == ['1a', '2b', '3c']
    ran.clear()
    with pytest.raises(ValueError, match='bad'), WorkerPool(1) as pool:
        pool.map(job, (1, 2, 3, 4), ('a', 'bad', 'c', 'd'))
    assert 4 not in ran


def test_no_command_waits_in_a_plain_pool_or_without_a_time_limit() -> None:
    """A server may: it goes on when a request is over."""
    source = Path(deepgym.__file__).parent
    texts = {
        path.relative_to(source).as_posix(): path.read_text(encoding='utf-8')
        for path in source.rglob('*.py')
    }
    plain = [name for name, text in texts.items() if 'with ThreadPoolExecutor(' in text]
    assert plain == ['api/routes.py']
    assert not [name for name, text in texts.items() if 'as_completed(' in text]
