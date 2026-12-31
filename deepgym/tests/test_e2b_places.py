"""The line in which DeepGym's runs wait for a place at E2B: who goes when, and how it ends."""

from __future__ import annotations

import subprocess
import sys
import threading
import time
import types
from collections.abc import Callable
from concurrent.futures import Future

import pytest

from deepgym.answer_clock import AnswerClock, clocked
from deepgym.exceptions import SandboxError, SandboxUnreachableError
from deepgym.sandboxes import Sandbox, open_now, open_sandbox, places
from deepgym.who_waits import AN_AGENT, ASYNCIO, NOBODY, Turn, agents_code, when_free
from deepgym.worker_pool import WorkerPool
from tests.e2b_account import Account, e2b_account, refusal, until  # noqa: F401


@pytest.fixture(autouse=True)
def nobody_asks_just_because_time_has_passed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(places, '_FULL_S', 1000)
    monkeypatch.setattr(places, 'LOOKS_UP_S', 0.01)


def of_a_run(make_room: Callable[[], object] | None = None) -> Sandbox:
    return when_free(open_sandbox, 'e2b', make_room=make_room)


def in_thread(work: Callable[[], object] = of_a_run) -> Future:
    future = Future()

    def run() -> None:
        try:
            future.set_result(work())
        except Exception as exc:
            future.set_exception(exc)

    threading.Thread(target=run, daemon=True).start()
    return future


def in_line(count: int) -> None:
    """Wait until so many stand there, and nobody asks."""
    until(lambda: [turn.asks for turn in places.E2B_SANDBOXES._line] == [False] * count)


def test_a_run_counts_on_what_ends_even_while_it_waits() -> None:
    kinds = [Turn(player, None) for player in (NOBODY, AN_AGENT, ASYNCIO)]
    have_a_place = [Turn(AN_AGENT, print), *kinds, None]  # a grader first, the caller's own last

    assert [[turn.counts_on(other) for other in have_a_place] for turn in kinds] == [
        [True, True, False, False, False],
        [True, True, True, False, False],
        [True, True, True, True, False],
    ]


def test_who_came_first_goes_first_and_a_run_that_has_begun_before_them(
    account: Account, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(places, 'LOOKS_UP_S', 1000)  # Each is told when it is its turn.
    account.limit, first, went, runs = 1, of_a_run(), [], []

    def run(name: str) -> None:
        box = of_a_run((lambda: None) if name.startswith('grader') else None)
        went.append(name)
        box.delete()

    for name in ('new 1', 'new 2', 'grader 1', 'grader 2'):
        runs.append(in_thread(lambda name=name: run(name)))
        in_line(len(runs))
    first.delete()

    assert [each.result(30) for each in runs] == [None] * 4
    assert went == ['grader 1', 'grader 2', 'new 1', 'new 2']


def test_once_others_leave_those_that_wait_come_faster_and_faster(
    account: Account, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(places, '_FULL_S', 1)
    account.running, runs = 10, [in_thread() for _ in range(10)]
    until(lambda: account.refused > 10)

    account.running, left = 0, time.monotonic()

    assert all(run.result(30) for run in runs) and time.monotonic() - left < 8


def test_a_place_that_gets_free_while_e2b_refuses_one_is_asked_for(account: Account) -> None:
    account.limit, ours, run = 2, [of_a_run(), of_a_run()], in_thread()
    in_line(1)
    account.plan = [refusal(2)]  # Another process takes the place of the first.

    for box in ours:
        box.delete()

    assert run.result(30)


def test_others_count_on_what_an_agents_code_runs(account: Account) -> None:
    account.limit, its_run, run = 1, agents_code(of_a_run), in_thread()
    in_line(1)
    time.sleep(0.1)

    its_run.delete()

    assert run.result(30)


def test_any_other_error_is_raised_and_the_next_one_goes_on(account: Account) -> None:
    account.limit, first, runs, down = 1, of_a_run(), [], SandboxUnreachableError('E2B: 503')
    for _ in range(2):
        runs.append(in_thread())
        in_line(len(runs))
    account.plan = [down, down]

    with pytest.raises(SandboxUnreachableError, match='503$'):
        open_sandbox('e2b')
    first.delete()

    assert runs[0].exception(30) is down and runs[1].result(30)


def test_too_many_in_one_second_is_no_full_account(
    account: Account, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(places, '_RATE_S', 0.01)
    account.plan = [refusal(None)] * 3

    with pytest.raises(SandboxUnreachableError, match='again later. DeepGym waits for'):
        open_sandbox('e2b')
    both = when_free(lambda: [open_sandbox('e2b'), open_sandbox('e2b')])
    assert len(both) == 2 and not account.plan and not caplog.records


def test_a_warning_says_once_that_the_account_is_full(
    account: Account, caplog: pytest.LogCaptureFixture
) -> None:
    for account.limit in (1, 2):
        first, run = of_a_run(), in_thread()  # Nobody waits, so the first one asks at once.
        in_line(1)
        first.delete()
        run.result(30)

    (said,) = [record.getMessage() for record in caplog.records]
    assert 'at most 1 sandboxes at once' in said
    assert all(name in said for name in ('max_parallel', '--max-parallel', '--concurrency'))


def test_after_ten_minutes_without_hope_it_ends_with_the_refusal(
    account: Account, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = types.SimpleNamespace(now=1000.0)
    monkeypatch.setattr(places, 'time', types.SimpleNamespace(monotonic=lambda: clock.now))
    account.limit, first, runs = 1, of_a_run(), [in_thread()]
    in_line(1)
    runs.append(in_thread())

    def asked(more_s: float) -> int:
        """How often in that time, while both still wait."""
        clock.now, before = clock.now + more_s, account.refused
        time.sleep(0.1)
        in_line(2)
        return account.refused - before

    assert asked(10_000) == 1  # The first one runs, and will end. Only one of them asks for all.
    account.running = 2  # Others are quicker.
    first.delete()
    assert asked(0) == 1 and asked(598) == 0
    late = in_thread()
    in_line(3)
    clock.now += 3

    failed = runs[0].exception(30)
    assert str(failed).startswith('E2B failed: 429: ') and failed.__cause__.status_code == 429
    assert 'No place got free in 10 minutes. To start fewer at once, lower' in str(failed)
    in_line(1)
    clock.now += 600
    assert late.exception(30) and not places.E2B_SANDBOXES._line


def test_what_does_not_wait_says_why(account: Account) -> None:
    account.limit, _own = 1, open_sandbox('e2b')
    for ask, why in {
        lambda: open_sandbox('e2b'): 'call dg.run_episode in the threads of a pool',
        lambda: agents_code(of_a_run): 'never in the code of an agent',
        of_a_run: 'a session of your own code open',
    }.items():
        with pytest.raises(SandboxUnreachableError, match=why) as failed:
            ask()
        assert 'sandboxes (1). If you need more, please visit' in str(failed.value)
        assert failed.value.__cause__.status_code == 429


def test_the_grader_of_a_session_of_the_callers_own_waits_for_its_place(
    account: Account, monkeypatch: pytest.MonkeyPatch
) -> None:
    account.limit, kept, own = 2, open_sandbox('e2b'), open_sandbox('e2b')
    account.plan = [refusal(2)] * 3  # E2B takes a moment until the place is free.
    monkeypatch.setattr(places, '_FULL_S', 0.05)
    fails = [SandboxError('E2B: 503')]

    def make_room() -> None:
        if fails:
            raise fails.pop()
        own.delete()

    assert in_thread(lambda: of_a_run(make_room)).result(30) and own.deleted and not kept.deleted


def test_ctrl_c_ends_the_wait(account: Account) -> None:
    for box in [of_a_run(), of_a_run(), of_a_run()]:
        box.delete()  # before anybody waits
    account.running = 10
    with pytest.raises(KeyboardInterrupt), WorkerPool(max_workers=1) as pool:
        run = pool.submit(of_a_run)
        in_line(1)
        assert 'one that was starting' not in open_now.names()
        raise KeyboardInterrupt
    assert 'interrupted' in str(run.exception(30))

    run = in_thread()
    in_line(1)
    with open_now.none_starts():
        assert 'interrupted' in str(run.exception(30))
    assert not places.E2B_SANDBOXES._line and account.refused == 2


def test_the_wait_is_not_the_answers_time_and_ends_with_the_deadline(account: Account) -> None:
    account.running, clock = 10, AnswerClock(deadline=time.monotonic() + 0.3)

    def with_a_deadline() -> None:
        with clocked(clock):
            of_a_run()

    run, _other = in_thread(with_a_deadline), until(lambda: account.refused) or in_thread()

    assert 'by the deadline of this run' in str(run.exception(30))
    time.sleep(0.1)
    in_line(1)
    (making,) = clock._made
    assert making.ended - making.began > 0.1 and account.refused == 1


@pytest.mark.skipif(sys.platform == 'win32', reason='no fork there')
def test_a_forked_process_has_none_of_its_parents() -> None:
    code = """
import os
from deepgym.sandboxes.places import E2B_SANDBOXES
box = E2B_SANDBOXES.take(type('Box', (), {}))
if not (child := os.fork()):
    os._exit(len(E2B_SANDBOXES._open))
assert os.waitpid(child, 0)[1] == 0 and len(E2B_SANDBOXES._open) == 1
"""
    subprocess.run([sys.executable, '-W', 'ignore', '-c', code], check=True)
