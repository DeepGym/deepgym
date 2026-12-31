"""Screen a batch of tasks: attempts run several at once, under an optional spend limit."""

from __future__ import annotations

import logging
import math
import threading
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import Future
from functools import partial
from typing import TYPE_CHECKING

from deepgym.screen import (
    NOT_RUN_AT_LOGIN_LIMIT,
    ScreenAttempt,
    Task,
    check_unchanged,
    screen_task,
    validate_screen_config,
)
from deepgym.worker_pool import WorkerPool, as_done, result_of

if TYPE_CHECKING:
    from deepgym.screen_start import StartState

logger = logging.getLogger(__name__)

RunAttempt = Callable[[Task, str, int], ScreenAttempt]
GradeStart = Callable[[Task], 'StartState']


class Spend:
    """Count what a screen's attempts cost and decide whether another one may start. None does
    once one of them has found the login at its limit.

    Args:
        max_usd: The spend at which no further attempt starts; None sets no limit.

    Raises:
        ValueError: If the limit is not a finite amount above 0.
    """

    def __init__(self, max_usd: float | None = None) -> None:
        if max_usd is not None and not (math.isfinite(max_usd) and max_usd > 0):
            raise ValueError(f'a spend limit must be a finite amount above 0, got {max_usd}')
        self._max_usd = max_usd
        self._known: list[float] = []
        self._unknown = 0
        self._running = 0
        self._why_unknown: set[str] = set()
        self._not_run = 0
        self._reached_at: float | None = None
        self._login_ended = False
        self._closed = False
        self._lock = threading.Lock()

    def run(
        self, run_attempt: RunAttempt, env: Task, model: str, number: int
    ) -> ScreenAttempt | str | None:
        """Run one attempt and count what it cost: an unknown amount if it raises.

        Args:
            run_attempt: Runs one attempt of a task with a model.
            env: The task.
            model: The model that attempts it.
            number: Which of the model's attempts at the task this is, from 1.

        Returns:
            What the attempt recorded, or None when it did not start: the limit is reached,
            or the screen is closed. If the login's limit kept it, that reason.
        """
        with self._lock:
            if self._closed:
                return None  # the screen stopped early and reads no further attempt
            if self._limit_reached():
                self._not_run += 1
                if self._reached_at is None and not self._unknown:
                    self._reached_at = math.fsum(self._known)
                return None
            if self._login_ended:
                self._not_run += 1
                return NOT_RUN_AT_LOGIN_LIMIT
            self._running += 1
        cost = why = None  # unknown until the attempt reports one: one that fails spent too
        login_ended = False
        try:
            attempt = run_attempt(env, model, number)
            cost, why = attempt.cost_usd, attempt.unknown_cost_reason
            login_ended = attempt.reason == 'login_limit'
            return attempt
        finally:
            with self._lock:
                self._running -= 1
                self._login_ended |= login_ended
                if cost is None:
                    self._unknown += 1
                    if why:
                        self._why_unknown.add(why)
                else:
                    self._known.append(cost)

    def _limit_reached(self) -> bool:
        """Tell whether the limit is reached. An attempt of unknown cost reaches it: not 0."""
        if self._max_usd is None:
            return False
        return self._unknown > 0 or math.fsum(self._known) >= self._max_usd

    def close(self) -> None:
        """Let no further attempt start. The ones running are left to finish."""
        with self._lock:
            self._closed = True

    def summary(self) -> dict[str, float | int | list[str] | None]:
        """Count the attempts that ran and add up their cost.

        Returns:
            ``attempts`` that ran and how many were ``not_run``; ``known_cost_usd``, the sum
            of the costs that are known, and how many are not (``unknown_cost_attempts``),
            with the reasons those that knew why gave (``unknown_cost_reasons``);
            ``cost_usd``, that sum when every cost is known and None otherwise;
            ``limit_reached_at_usd``, what had been spent when the limit first kept an
            attempt from starting, None when it kept none or an unknown cost stopped them.
        """
        with self._lock:
            known = math.fsum(self._known)
            unknown = self._unknown + self._running  # Ctrl-C leaves some that still run
            return {
                'attempts': len(self._known) + unknown,
                'cost_usd': None if unknown else known,
                'known_cost_usd': known,
                'unknown_cost_attempts': unknown,
                'unknown_cost_reasons': sorted(self._why_unknown),
                'not_run': self._not_run,
                'limit_reached_at_usd': self._reached_at,
            }


def _as_tasks_finish(started: Mapping[str, list[Future]]) -> Iterator[str]:
    """Yield each task's name as soon as the last of its attempts has finished.

    Raises:
        BaseException: What an attempt raised, as soon as that attempt has finished.
    """
    task_of = {attempt: name for name, attempts in started.items() for attempt in attempts}
    unfinished = Counter(task_of.values())
    for attempt in as_done(task_of):
        attempt.result()  # a failed attempt fails the screen now, not once its task is read
        name = task_of[attempt]
        unfinished[name] -= 1
        if not unfinished[name]:
            yield name


def screen_batch(
    tasks: Mapping[str, Task],
    run_attempt: RunAttempt,
    record: Callable[[dict], None],
    *,
    spend: Spend,
    concurrency: int,
    manifest: Mapping[str, str],
    model: str,
    attempts: int,
    min_valid: int,
    gate: bool,
    second_model: str | None,
    grade_start: GradeStart | None,
) -> None:
    """Screen every task, with at most *concurrency* attempts running at once.

    First each task's untouched start state is graded, up to *concurrency* at once, and a
    task it stops is recorded with no attempt. Attempts start in task order. A task that is
    not gated starts all its attempts as workers come free. A gated task runs one attempt
    at a time, since each verdict decides whether it has another, so gated tasks run side
    by side. A failure stops the screen: once it is seen no further start state is graded and
    no further attempt starts, and the ones running are left to finish. Ctrl-C waits for none.

    Args:
        tasks: The tasks by name.
        run_attempt: Runs one attempt of a task with a model.
        record: Takes each task's record as soon as its last attempt finishes.
        spend: Counts what the attempts cost and applies the spend limit, if it has one.
        concurrency: The most attempts running at once.
        manifest: Each task's fingerprint when the screen was planned.
        model: The primary model.
        attempts: Attempts per model and task.
        min_valid: Verdicts a task needs for a band.
        gate: Whether the tasks are gated.
        second_model: A gated screen's second model, if it has one.
        grade_start: Grades a task's untouched start state; None screens without it.

    Raises:
        ValueError: If the plan is one `validate_screen_config` refuses, or a task changed
            after the screen was planned.
    """
    plan = {
        'model': model,
        'attempts': attempts,
        'min_valid': min_valid,
        'gate': gate,
        'second_model': second_model,
    }
    validate_screen_config(**plan)
    start = partial(spend.run, run_attempt)
    states: dict[str, StartState | None] = dict.fromkeys(tasks)

    def screen(name: str, attempt: Callable[[Task, str, int], ScreenAttempt | str | None]) -> dict:
        return screen_task(
            name,
            tasks[name],
            attempt,
            expected_sha256=manifest[name],
            start_state=states[name],
            **plan,
        )

    def graded_start(grade: GradeStart, name: str) -> StartState:
        """Grade a task's start state, checking the task is as planned before and after."""
        check_unchanged(name, tasks[name], manifest[name])
        graded = grade(tasks[name])
        check_unchanged(name, tasks[name], manifest[name])
        return graded

    def start_unchanged(name: str, number: int) -> ScreenAttempt | str | None:
        """Start one attempt of a task that is not gated, checking the task is as planned
        before it starts and after it ends, as ``screen_task`` does around a gated one."""
        check_unchanged(name, tasks[name], manifest[name])
        attempt = start(tasks[name], model, number)
        check_unchanged(name, tasks[name], manifest[name])
        return attempt

    gradings: dict[str, Future[StartState]] = {}
    with WorkerPool(max_workers=concurrency) as pool:
        try:
            if grade_start is not None:
                gradings = {name: pool.submit(graded_start, grade_start, name) for name in tasks}
            for name, grading in gradings.items():
                states[name] = state = result_of(grading)
                if state.stopped:
                    record(screen(name, start))  # with no attempt: none is started
            going = [name for name, graded in states.items() if not (graded and graded.stopped)]
            if gate:
                for row in as_done([pool.submit(screen, name, start) for name in going]):
                    record(row.result())
            else:
                numbers = range(1, attempts + 1)
                started = {
                    name: [pool.submit(start_unchanged, name, number) for number in numbers]
                    for name in going
                }
                for name in _as_tasks_finish(started):
                    outcomes = started[name]  # read in attempt order to make the record
                    record(screen(name, lambda _env, _model, n: outcomes[n - 1].result()))
        except Exception:
            logger.warning('Screen stopped early: attempts still running will finish first.')
            raise
        finally:
            for grading in gradings.values():
                grading.cancel()  # a start state not yet being graded never is
            spend.close()
