"""Run a screen's attempts several at once, in task order and under a spend limit.

The attempts here call no model: each returns what a real one would record.
"""

import threading
from collections.abc import Callable

import pytest

from deepgym.models import Environment
from deepgym.screen import ScreenAttempt
from deepgym.screen_batch import GradeStart, Spend, screen_batch
from deepgym.traces.schema import environment_sha256

WAIT = 30  # seconds before a test gives up on attempts that should be running together
Attempt = Callable[[Environment, str, int], ScreenAttempt | None]


def recorded(env: Environment, model: str, number: int, **fields: object) -> ScreenAttempt:
    """What an attempt that scored 0.2 at no known cost records, unless *fields* say otherwise."""
    verdict = {'score': 0.2, 'passed': False, **fields}
    return ScreenAttempt(trace_id=f'{env.task}-{model}-{number}', **verdict)


def screen(
    tasks: list[str],
    attempt: Attempt,
    *,
    concurrency: int,
    attempts: int = 2,
    spend: Spend | None = None,
    record: Callable[[dict], None] | None = None,
    gate: bool = False,
    grade_start: GradeStart | None = None,
) -> list[dict]:
    """Screen *tasks* (each a task of that name) and return their records as handed over."""
    envs = {name: Environment(task=name, verifier_code='return 1.0') for name in tasks}
    rows: list[dict] = []
    screen_batch(
        envs,
        attempt,
        record or rows.append,
        spend=spend or Spend(),
        concurrency=concurrency,
        manifest={name: environment_sha256(env) for name, env in envs.items()},
        model='m',
        attempts=attempts,
        min_valid=1,
        gate=gate,
        second_model=None,
        grade_start=grade_start,
    )
    return rows


def numbers(entries: list[dict]) -> list[int]:
    return [entry['number'] for entry in entries]


def closing(spend: Spend, monkeypatch: pytest.MonkeyPatch) -> threading.Event:
    """Return an event that is set once *spend* lets no further attempt start."""
    closed = threading.Event()
    close = spend.close
    monkeypatch.setattr(spend, 'close', lambda: (close(), closed.set()))
    return closed


@pytest.mark.parametrize('gate', [False, True])
def test_a_batch_refuses_a_plan_without_attempts_before_it_starts_one(gate: bool) -> None:
    with pytest.raises(ValueError, match='attempts must be a positive integer'):
        screen(['a'], recorded, concurrency=1, attempts=0, gate=gate)


def test_a_batch_runs_as_many_attempts_at_once_as_its_concurrency() -> None:
    together = threading.Barrier(3)
    lock = threading.Lock()
    running = most = 0

    def attempt(env: Environment, model: str, number: int) -> ScreenAttempt:
        nonlocal running, most
        with lock:
            running += 1
            most = max(most, running)
        together.wait(timeout=WAIT)  # returns once three attempts are running
        with lock:
            running -= 1
        return recorded(env, model, number)

    rows = screen(['a', 'b'], attempt, concurrency=3, attempts=3)

    assert most == 3
    assert sorted(row['task_id'] for row in rows) == ['a', 'b']
    assert [row['attempted'] for row in rows] == [3, 3]
    assert [row['not_run'] for row in rows] == [[], []]


def test_attempts_start_in_task_order() -> None:
    calls: list[tuple[str, int]] = []

    def attempt(env: Environment, model: str, number: int) -> ScreenAttempt:
        calls.append((env.task, number))
        return recorded(env, model, number)

    rows = screen(['a', 'b'], attempt, concurrency=1)

    assert calls == [('a', 1), ('a', 2), ('b', 1), ('b', 2)]
    assert [row['task_id'] for row in rows] == ['a', 'b']


def test_a_task_is_recorded_as_soon_as_its_last_attempt_finishes() -> None:
    fast_recorded = threading.Event()
    rows: list[dict] = []

    def attempt(env: Environment, model: str, number: int) -> ScreenAttempt:
        if env.task == 'slow':
            assert fast_recorded.wait(WAIT)  # the task after it is already on record
        return recorded(env, model, number)

    def record(row: dict) -> None:
        rows.append(row)
        if row['task_id'] == 'fast':
            fast_recorded.set()

    screen(['slow', 'fast'], attempt, concurrency=2, attempts=1, record=record)

    assert [row['task_id'] for row in rows] == ['fast', 'slow']
    assert [row['valid'] for row in rows] == [1, 1]


def test_a_record_reads_attempts_in_attempt_order_whatever_order_they_finish_in() -> None:
    finished = {number: threading.Event() for number in (1, 2, 3)}

    def attempt(env: Environment, model: str, number: int) -> ScreenAttempt:
        if number < 3:
            assert finished[number + 1].wait(WAIT)  # the later attempt finishes first
        finished[number].set()
        day = '01' if number == 1 else '02'
        return recorded(env, model, number, served_models=(f'x-2026-05-{day}',))

    (row,) = screen(['a'], attempt, concurrency=3, attempts=3)

    assert numbers(row['attempts']) == [1, 2, 3]
    # The first attempt's snapshot is the task's, though it was the last to report one.
    reasons = [entry['reason'] for entry in row['attempts']]
    assert reasons == [None, 'model_changed', 'model_changed']


def test_gated_tasks_run_side_by_side_each_one_attempt_at_a_time() -> None:
    together = threading.Barrier(2)
    lock = threading.Lock()
    running = {'a': 0, 'b': 0}
    calls: dict[str, list[int]] = {'a': [], 'b': []}
    overlapped: list[str] = []

    def attempt(env: Environment, model: str, number: int) -> ScreenAttempt:
        with lock:
            running[env.task] += 1
            if running[env.task] > 1:
                overlapped.append(env.task)
        calls[env.task].append(number)
        together.wait(timeout=WAIT)  # returns once an attempt of each task is running
        with lock:
            running[env.task] -= 1
        return recorded(env, model, number)

    rows = screen(['a', 'b'], attempt, concurrency=2, gate=True)

    assert calls == {'a': [1, 2], 'b': [1, 2]} and not overlapped
    assert [row['gate']['decision'] for row in rows] == ['below_threshold', 'below_threshold']


def test_a_spend_limit_stops_new_attempts_and_lists_the_rest_as_not_run() -> None:
    calls: list[tuple[str, int]] = []
    spend = Spend(1.0)

    def attempt(env: Environment, model: str, number: int) -> ScreenAttempt:
        calls.append((env.task, number))
        return recorded(env, model, number, cost_usd=0.5)

    first, second = screen(['a', 'b'], attempt, concurrency=1, spend=spend)

    assert calls == [('a', 1), ('a', 2)]  # 0.5, then 1.0: the limit is reached, not yet passed
    assert (first['attempted'], first['not_run']) == (2, [])
    assert (second['attempted'], second['attempts'], second['band']) == (0, [], 'unmeasured')
    assert second['not_run'] == [
        {'model': 'm', 'number': number, 'reason': 'not run (spend limit)'} for number in (1, 2)
    ]
    assert spend.summary() == {
        'attempts': 2,
        'cost_usd': 1.0,
        'known_cost_usd': 1.0,
        'unknown_cost_attempts': 0,
        'unknown_cost_reasons': [],
        'not_run': 2,
        'limit_reached_at_usd': 1.0,
    }


def test_a_spend_limit_never_cuts_a_running_attempt() -> None:
    together = threading.Barrier(2)
    spend = Spend(0.5)

    def attempt(env: Environment, model: str, number: int) -> ScreenAttempt:
        together.wait(timeout=WAIT)  # both are running before either reports what it cost
        return recorded(env, model, number, cost_usd=0.6)

    (row,) = screen(['a'], attempt, concurrency=2, attempts=4, spend=spend)

    assert numbers(row['attempts']) == [1, 2] and row['valid'] == 2
    assert numbers(row['not_run']) == [3, 4]
    assert spend.summary()['cost_usd'] == pytest.approx(1.2)  # over the limit by one attempt


@pytest.mark.parametrize(('limit', 'started'), [(1.0, [1]), (None, [1, 2, 3])])
def test_an_unknown_cost_stops_new_attempts_only_under_a_spend_limit(
    limit: float | None, started: list[int]
) -> None:
    spend = Spend(limit)

    (row,) = screen(['a'], recorded, concurrency=1, attempts=3, spend=spend)

    assert numbers(row['attempts']) == started
    assert spend.summary() == {
        'attempts': len(started),
        'cost_usd': None,  # unknown, however little the known part is
        'known_cost_usd': 0.0,
        'unknown_cost_attempts': len(started),
        'unknown_cost_reasons': [],
        'not_run': 3 - len(started),
        'limit_reached_at_usd': None,  # the unknown cost stopped it, not what was spent
    }


@pytest.mark.parametrize('failure', [OSError('disk full'), KeyboardInterrupt()])
def test_a_screen_that_fails_or_is_interrupted_starts_no_further_attempt(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, failure: BaseException
) -> None:
    """A failure waits for the attempt that still runs. Ctrl-C does not."""
    calls: list[tuple[str, int]] = []
    running, over = threading.Event(), threading.Event()
    spend = Spend()
    closed = closing(spend, monkeypatch)
    waits = isinstance(failure, Exception)

    def attempt(env: Environment, model: str, number: int) -> ScreenAttempt:
        calls.append((env.task, number))
        if env.task == 'second':
            running.set()
            assert (closed if waits else over).wait(WAIT)
        return recorded(env, model, number)

    def record(row: dict) -> None:
        assert running.wait(WAIT)
        raise failure

    with pytest.raises(type(failure)):
        screen(['first', 'second'], attempt, concurrency=1, spend=spend, record=record)

    assert calls == [('first', 1), ('first', 2), ('second', 1)]
    assert spend.summary()['not_run'] == 0  # the stop left the last one out, not a spend limit
    assert spend.summary()['unknown_cost_attempts'] == 3  # one that still runs costs too
    assert ('attempts still running will finish first' in caplog.text) is waits
    over.set()


def test_an_attempt_that_fails_stops_the_screen_at_once_at_an_unknown_cost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []
    spend = Spend()
    closed = closing(spend, monkeypatch)

    def attempt(env: Environment, model: str, number: int) -> ScreenAttempt:
        calls.append(number)
        if number == 1:
            raise OSError('disk full')
        assert closed.wait(WAIT)  # the next in line may start before the screen sees the failure
        return recorded(env, model, number, cost_usd=0.5)

    with pytest.raises(OSError, match='disk full'):
        screen(['a'], attempt, concurrency=1, attempts=3, spend=spend)

    assert 3 not in calls  # the screen did not wait for the rest of the task to run
    assert spend.summary() == {
        'attempts': len(calls),
        'cost_usd': None,  # the attempt that failed may have spent: unknown, not 0
        'known_cost_usd': 0.5 * (len(calls) - 1),
        'unknown_cost_attempts': 1,
        'unknown_cost_reasons': [],
        'not_run': 0,
        'limit_reached_at_usd': None,
    }
