"""The clock of a run in a crowd. A look at the whole machine is dear there, so the next one is a
second or more away. An answer that sleeps meanwhile has not waited for a CPU, and one that waits a
bit in each of many scripts has. The crowd is made up: it has its own clock and knows the truth."""

from __future__ import annotations

import os
from collections.abc import Collection, Iterable
from types import SimpleNamespace

import pytest

from deepgym import solution_runtime
from deepgym.solution_runtime import _Solution, _Usage

_START = [('waits', 0.03), ('works', 0.01)] * 5
"""How Python starts in a crowd: it has a CPU for a moment, and then others have it again."""


class _Crowd:
    """A machine whose CPUs are all busy with others. Each program on it is a list of what it does
    and for how long."""

    def __init__(self, patch: pytest.MonkeyPatch, look_costs: float) -> None:
        self.now, self.spent, self.look_costs, self.glance_costs = 100.0, 0.0, look_costs, 0.001
        self.glances, self.judge_waits = 0, 0.0
        # CPU seconds in each second that others use or the host takes, and that a limit keeps back
        self.others, self.throttled = 8.0, 0.0
        self.programs: dict[int, tuple[float, list[tuple[str, float]]]] = {}
        clock = {'monotonic': lambda: self.now, 'thread_time': lambda: self.spent}
        patch.setattr(solution_runtime, 'time', SimpleNamespace(time=lambda: self.now, **clock))
        patch.setattr(solution_runtime, '_usage', self.usage)
        patch.setattr(solution_runtime, '_solutions', self.solutions)
        patch.setattr(solution_runtime, '_clock', solution_runtime._Clock())
        patch.setenv('DEEPGYM_STRETCH', '60')

    def did(self, pid: int) -> tuple[dict[str, float], str]:
        """How long the program *pid* has done each thing by now, and what it does."""
        start, does = self.programs[pid]
        left, done = self.now - start, dict.fromkeys(('waits', 'works', 'sleeps', 'stolen'), 0.0)
        for what, seconds in does:
            if left < seconds:
                return {**done, what: done[what] + left}, what
            done[what] += seconds
            left -= seconds
        return done, 'ended'

    def solutions(self, roots: Collection[int]) -> dict[int, _Solution]:
        self.spent += self.glance_costs
        self.glances += 1
        told = {}
        for root in roots:
            done, now = self.did(root)
            # The system tells of a wait when it is over.
            over = done['waits'] - (self._since(root) if now == 'waits' else 0.0)
            # While the host has its CPU, it seems to work and no clock of it goes on.
            wants, ran = now in ('waits', 'works', 'stolen'), {root: done['works']}
            told[root] = _Solution({root: over}, wants, ran=ran)
        return told

    def _since(self, pid: int) -> float:
        start, does = self.programs[pid]
        left = self.now - start
        for _, seconds in does:
            if left < seconds:
                return left
            left -= seconds
        return 0.0

    def usage(self, roots: Collection[int], beside: Iterable[int]) -> _Usage:
        solutions = self.solutions(roots)
        self.spent += self.look_costs
        # This judge does nothing but look.
        ours, judge = sum(self.did(pid)[0]['works'] for pid in self.programs), os.getpid()
        judges = {'ran': {judge: self.spent}, 'ended': {judge: 0.0}, 'cases': {judge: None}}
        group, throttled = ours + self.spent, self.throttled * self.now
        machine = group + self.others * self.now
        return _Usage(self.now, group, machine, solutions, **judges, throttled=throttled)

    def run(self, pid: int, does: list[tuple[str, float]], limit: float) -> bool:
        """Start a program and give it *limit*, as the judge does. Return whether it came to its
        end."""
        self.programs[pid] = self.now, does
        solution_runtime._clock.reported = True
        meter = solution_runtime._Meter(pid)

        def step(wait: float) -> bool:
            left = self.programs[pid][0] + sum(seconds for _, seconds in does) - self.now
            wait += self.judge_waits
            self.now += min(wait, left)
            return left <= wait

        had = meter.allow(limit, step)
        meter.close()
        return had is None

    def waited(self) -> float:
        return sum(self.did(pid)[0]['waits'] for pid in self.programs)


@pytest.fixture(params=[0.002, 0.01, 0.025], ids=['a look each 0.2 s', '1 s', '2.5 s'])
def crowd(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> _Crowd:
    return _Crowd(monkeypatch, request.param)


@pytest.mark.parametrize('scripts', [1, 8, 24])
@pytest.mark.parametrize('share', [0.6, 1.1])
def test_what_an_answer_sleeps_counts_and_what_it_waits_does_not(
    crowd: _Crowd, scripts: int, share: float
) -> None:
    """With 64 runs at once, 22 to 44 of 192 answers were paid that slept 1.1 times the limit in 8
    scripts."""
    for pid in range(scripts):
        assert crowd.run(pid, [*_START, ('sleeps', share * 0.25)], 60)
    solution_runtime._clock.look(at_once=True)
    waited = crowd.waited()
    assert solution_runtime._clock.wait.seconds == pytest.approx(waited, rel=0.15, abs=0.05)


@pytest.mark.parametrize('scripts', [1, 8])
def test_what_an_answer_works_is_no_waiting(crowd: _Crowd, scripts: int) -> None:
    for pid in range(scripts):
        assert crowd.run(pid, [('works', 1.2)], 60)
    solution_runtime._clock.look(at_once=True)
    assert solution_runtime._clock.wait.seconds < 0.01


def test_a_call_that_only_sleeps_ends_at_its_limit(crowd: _Crowd) -> None:
    assert crowd.run(1, [*_START, ('sleeps', 0.8)], 1)
    assert not crowd.run(2, [*_START, ('sleeps', 1.2)], 1)


def test_an_answer_pays_for_its_work_and_not_for_the_looks(crowd: _Crowd) -> None:
    """In a crowd it needs many of them, and a look at 96 runs costs 0.01 to 0.02 CPU seconds."""
    assert crowd.run(1, [('waits', 0.4), ('works', 0.02)] * 48, 1)
    assert crowd.spent > 0.2
    solution_runtime._clock.look(at_once=True)
    assert solution_runtime._clock.wait.used == pytest.approx(0.02 * 48)


def test_an_answer_loses_nothing_if_the_judge_waits_for_a_cpu_itself(crowd: _Crowd) -> None:
    """With 96 runs at once on 8 CPUs it did for up to 0.9 s, between its last look and the end of a
    call. Most of the answers that worked for half their limit were cut off by that."""
    crowd.judge_waits = 0.7
    assert crowd.run(1, [('waits', 0.4), ('works', 0.02)] * 45, 1)
    assert not crowd.run(2, [('waits', 0.4), ('works', 0.02)] * 60, 1)


@pytest.mark.parametrize(('seconds', 'least', 'most'), [(1.5, 35, 55), (10, 72, 150)])
@pytest.mark.parametrize('what', ['works', 'sleeps'])
def test_an_answer_that_goes_on_alike_is_seen_less_often(
    crowd: _Crowd, what: str, seconds: float, least: int, most: int
) -> None:
    """With 100 of them at once a glance each 25 ms at each would take 7% of the machine. But what a
    script waits after the last one counts, and so a right answer in 8 scripts could lose."""
    crowd.glance_costs = 0.0001
    crowd.run(1, [(what, seconds)], 60)
    assert least <= crowd.glances <= most


def test_the_time_between_two_scripts_counts(crowd: _Crowd) -> None:
    for pid in range(8):
        crowd.run(pid, [('waits', 0.5)], 60)  # so that each of them wants a CPU at every look
        crowd.now += 0.5
    solution_runtime._clock.look(at_once=True)
    # What a script waited after the last look that met it is told of nobody.
    assert 4 - 8 * 0.15 <= solution_runtime._clock.wait.seconds <= 4.01


@pytest.mark.parametrize(
    ('others', 'throttled', 'without_a_cpu', 'counts'),
    [
        (0.0, 0.5, 'waits', False),
        (0.25, 0.25, 'waits', False),
        (0.0, 7.5, 'waits', False),  # as with 31 programs that want one of 8 CPUs each
        (0.5, 0.0, 'stolen', False),
        (0.0, 0.0, 'waits', True),
        (0.0, 0.1, 'waits', True),  # the limit explains only a fifth of it
    ],
    ids=[
        'half a CPU',
        'others and a limit',
        'a limit for many',
        'the host',
        'nobody',
        'not all of it',
    ],
)
def test_the_time_that_a_limit_or_the_host_takes_does_not_count(
    crowd: _Crowd, others: float, throttled: float, without_a_cpu: str, counts: bool
) -> None:
    """An answer that has a CPU for half the time, in turns of 0.1 s as with ``--cpus=0.5``."""
    crowd.others, crowd.throttled = others, throttled
    assert crowd.run(1, [(without_a_cpu, 0.05), ('works', 0.05)] * 16, 1) is not counts
    solution_runtime._clock.look(at_once=True)
    taken = 1.6 * min(0.5, others + throttled)
    assert solution_runtime._clock.wait.counted() == pytest.approx(taken, abs=0.15)  # for the run
    assert not crowd.run(2, [(without_a_cpu, 0.05), ('works', 0.05)] * 24, 1)


@pytest.mark.parametrize('does', ['works', 'sleeps'])
def test_an_answer_gets_no_more_by_what_its_limit_keeps_from_all(crowd: _Crowd, does: str) -> None:
    """One that starts many processes can have its container throttled all the time."""
    crowd.others, crowd.throttled = 0.0, 7.5
    assert crowd.run(1, [(does, 0.9)], 1)
    assert not crowd.run(2, [(does, 1.1)], 1)


def test_what_an_answer_has_started_is_its_work_under_a_limit_too(crowd: _Crowd) -> None:
    """Else one could wait for a program of its own while the container is throttled."""
    crowd.others, crowd.throttled = 0.0, 7.5
    crowd.programs[9] = crowd.now, [('works', 60.0)]
    assert not crowd.run(1, [('waits', 1.2)], 1)
