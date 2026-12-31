"""When a run stops waiting for a place at E2B, or never begins to, and what it says then."""

from __future__ import annotations

import threading
import time
import types
from collections.abc import Callable
from functools import partial

import pytest

from deepgym.exceptions import SandboxUnreachableError
from deepgym.sandboxes import Sandbox, open_sandbox, places
from deepgym.who_waits import ASYNCIO, agents_code, when_free
from tests.e2b_account import Account, e2b_account, refusal, until  # noqa: F401
from tests.test_e2b_places import (
    in_line,
    in_thread,
    nobody_asks_just_because_time_has_passed,  # noqa: F401
    of_a_run,
    of_an_answer,
    stopped_clock,  # noqa: F401
)


def test_after_ten_minutes_without_hope_it_ends_with_the_refusal(
    account: Account, clock: types.SimpleNamespace
) -> None:
    account.limit, first, runs = 1, of_a_run(), [in_thread()]
    in_line(1)
    runs.append(in_thread())

    def asked(more_s: float) -> int:
        """How often in that time, while both still wait."""
        clock.now, before = clock.now + more_s, account.refused
        time.sleep(0.1)
        in_line(2)
        return account.refused - before

    assert asked(1700) == 1  # The first one runs, and will end. Only one of them asks for all.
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


def test_the_second_sandbox_of_a_run_has_ten_minutes_of_its_own(
    account: Account, clock: types.SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Others have all places but one, and that one too from the run's first sandbox on."""
    monkeypatch.setattr(places, '_FULL_S', 3)
    account.running = 10

    def opens_two() -> Sandbox:
        first = open_sandbox('e2b')
        account.running = 11
        first.delete()
        return open_sandbox('e2b')

    run = in_thread(partial(when_free, opens_two))
    in_line(1)
    clock.now += 590
    time.sleep(0.1)
    in_line(1)
    account.running = 9
    clock.now += 3
    until(lambda: account.running == 10)

    for passes in (0, 599):
        clock.now += passes
        time.sleep(0.1)
        in_line(1)
    clock.now += 1

    assert 'No place got free in 10 minutes' in str(run.exception(30))


@pytest.mark.parametrize(
    ('who', 'minutes', 'why'),
    [(of_a_run, 30, 'What plays there may need'), (of_an_answer, 1, 'The agent of an episode')],
)
def test_who_waits_gives_up_once_nothing_happens_any_more(
    account: Account, clock: types.SimpleNamespace, who: Callable, minutes: int, why: str
) -> None:
    """What has the places could be waiting for a thread that waits here, or for the run itself."""
    account.limit, box, its_runs = 2, of_a_run(), [agents_code(of_a_run)]
    runs = [in_thread(who), in_thread(who)]
    in_line(2)

    def passes(seconds: float) -> None:
        clock.now += seconds
        time.sleep(0.1)

    def a_command() -> None:
        with places.E2B_SANDBOXES.at_work():
            passes(100_000)

    def another_process_is_quicker() -> None:
        account.limit = 1
        its_runs.pop().delete()

    def an_agents_code_runs_one() -> None:
        account.limit = 2
        its_runs.append(agents_code(of_a_run))

    for happens in (a_command, another_process_is_quicker, an_agents_code_runs_one):
        passes(60 * minutes - 1)
        happens()
    passes(60 * minutes - 1)
    in_line(2)
    passes(1)

    for run in (*runs, in_thread(who)):  # and who comes after that, at once
        assert f"in this process's sandboxes for {minutes} min. {why}" in str(run.exception(30))
    box.delete()
    assert of_a_run()


def test_of_the_rollouts_that_got_one_of_two_one_gives_up_after_a_minute(
    account: Account, clock: types.SimpleNamespace
) -> None:
    """All ten places could belong to such rollouts. Once one ends, the others go on."""
    account.limit, held, opened = 2, [of_a_run(), of_a_run()], []
    a, b, has_none = object(), object(), object()
    for rollout in (a, b, a, b, has_none):
        opened.append(in_thread(partial(of_a_run, player=ASYNCIO, rollout=rollout)))
        in_line(len(opened))
    for box in held:
        box.delete()
    in_line(3)
    clock.now += 59
    time.sleep(0.1)
    in_line(3)

    clock.now += 1
    in_line(2)

    time.sleep(0.1)
    ((ended, refused),) = [(n, run) for n, run in enumerate(opened[2:]) if run.done()]
    assert 'for 1 min. Its rollout has one that' in str(refused.exception())
    opened[ended].result().delete()
    assert opened[3 - ended].result(30)


def test_a_grader_waits_ten_minutes_beside_a_session_of_the_callers_own(
    account: Account, clock: types.SimpleNamespace
) -> None:
    account.limit, _own, grader = 1, open_sandbox('e2b'), in_thread(lambda: of_a_run(print))
    in_line(1)
    clock.now += 599
    time.sleep(0.1)
    in_line(1)

    clock.now += 1

    assert 'No place got free in 10 minutes' in str(grader.exception(30))


def test_a_session_of_the_callers_own_that_comes_later_ends_the_wait(account: Account) -> None:
    account.limit, _box, run = 1, of_a_run(), in_thread()
    in_line(1)
    account.limit = 2

    _own = open_sandbox('e2b')

    assert 'a session of your own code open' in str(run.exception(30))


def test_beside_a_session_of_the_callers_own_e2b_is_asked_for_each_run(account: Account) -> None:
    """Its client tries for a second, in which a place can get free."""
    _own, line, asked, ends = open_sandbox('e2b'), places.E2B_SANDBOXES, [], threading.Event()

    def refused(until_: Callable[[], object] = bool) -> Sandbox:
        asked.append(1)
        until_()
        raise refusal(1)

    slow = in_thread(lambda: when_free(line.take, lambda: refused(ends.wait)))
    until(lambda: asked)

    for _ in range(2):
        with pytest.raises(SandboxUnreachableError, match='a session of your own code open'):
            when_free(line.take, refused)
    ends.set()

    assert slow.exception(30) and len(asked) == 3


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
