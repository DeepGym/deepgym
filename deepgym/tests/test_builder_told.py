"""What a headless build says of the checks that its agent asks for."""

from __future__ import annotations

import contextlib
import os
import re
import sys
import threading
import time
from collections.abc import Callable
from datetime import datetime, timedelta
from functools import partial
from pathlib import Path
from subprocess import CompletedProcess
from types import SimpleNamespace

import pytest

from deepgym.cli_output import goes_on_unread
from deepgym.factory import builder_told
from deepgym.factory.builder_told import Told
from deepgym.process_groups import runs_here
from deepgym.qa import QACheck, QAReport, run_qa
from deepgym.qa.report import MUTANTS_CHECK
from tests import checks_stand_in, repair_stand_in, test_builder
from tests.build_records import WAIT_SECONDS, a_report
from tests.checks_stand_in import DOWN, QA, asks, asks_in_vain, takes
from tests.repair_stand_in import Agent, repaired
from tests.resume_stand_in import Claude, stopped
from tests.test_factory import _cli

source = test_builder.source  # The same fixtures, bound here so pytest finds them by name.
claude_fixture, gate = checks_stand_in.claude_fixture, checks_stand_in.gate
claude, qa = checks_stand_in.claude, checks_stand_in.qa
gym_fixture, gym = repair_stand_in.gym_fixture, repair_stand_in.gym
agent, hole = repair_stand_in.agent, repair_stand_in.hole
pytestmark = test_builder.pytestmark  # The host's CLI homes are the test's, as there.

_MANY = 'That can take many minutes.'


class Clock:
    """The time and the timer of these lines. Both move only as something :meth:`lasts`."""

    def __init__(self) -> None:
        self._at = self._due = datetime(2027, 1, 1, 9, 30, 55)
        self._ring: Callable[[], object] | None = None

    def now(self) -> datetime:
        return self._at

    def monotonic(self) -> float:
        return self._at.timestamp()

    def timer(
        self, seconds: float, rings: Callable[..., object], args: tuple[object, ...]
    ) -> Clock:
        self._due, self._ring = self._at + timedelta(seconds=seconds), partial(rings, *args)
        return self

    def start(self) -> None:
        """It has started."""

    def cancel(self) -> None:
        self._ring = None

    def join(self) -> None:
        if self._ring:  # Nobody has cancelled it.
            self.lasts((self._due - self._at).total_seconds())

    def lasts(self, seconds: float) -> None:
        end = self._at + timedelta(seconds=seconds)
        if self._ring and self._due <= end:
            self._at, rings, self._ring = self._due, self._ring, None
            rings()
        self._at = end


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    clock = Clock()
    monkeypatch.setattr(builder_told, 'time', clock)
    monkeypatch.setattr(builder_told, 'datetime', clock)
    timers = SimpleNamespace(Timer=clock.timer, Event=threading.Event)
    monkeypatch.setattr(builder_told, 'threading', timers)
    return clock


def _said(capsys: pytest.CaptureFixture[str]) -> list[str]:
    """The lines on checks, each with its time."""
    return re.findall(r'^\d\d:\d\d Check .*$', capsys.readouterr().out, re.M)


def test_it_says_when_each_has_begun_and_what_it_found(
    claude: Claude, qa: QA, clock: Clock, capsys: pytest.CaptureFixture[str]
) -> None:
    qa.meanwhile = partial(clock.lasts, 50)
    qa.ends = [{'controls': 'fail'}, {'controls': 'inconclusive'}, DOWN, {}]
    claude.works = [takes(claude, asks, asks, asks_in_vain, asks)]

    assert claude.built() == 0

    last = 'The last whole check took 50 s.'
    assert _said(capsys) == [
        f'09:30 Check 1 of the gym has begun, with --mode docker. {_MANY}',
        '09:31 Check 1 failed after 50 s. controls: What it says. The build goes on.',
        f'09:31 Check 2 of the gym has begun, with --mode docker. {last}',
        '09:32 Check 2 could not decide after 50 s. controls: What it says. The build goes on.',
        f'09:32 Check 3 of the gym has begun, with --mode docker. {last}',
        '09:33 Check 3 ended without a result after 50 s. The build goes on.',
        f'09:33 Check 4 of the gym has begun, with --mode docker. {last}',
        '09:34 Check 4 passed after 50 s. The build goes on.',
    ]


@pytest.mark.parametrize('how', ['--headless', ''])
def test_so_does_a_repair(
    how: str,
    gym: Path,
    hole: str,
    agent: Agent,
    clock: Clock,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """In a terminal the agent has the screen."""

    def runs(*asked: object) -> QAReport:
        clock.lasts(60)
        return run_qa(*asked)

    monkeypatch.setattr('deepgym.factory.repair_gate.run_qa', runs)

    assert repaired(gym, how) == 0

    told = [
        f'Check 1 of the gym has begun, with --mode local. {_MANY}',
        'Check 1 passed after 1 min 0 s. The build goes on.',
    ]
    assert [line[6:] for line in _said(capsys)] == (told if how else [])


def test_a_build_in_a_terminal_says_nothing(
    claude: Claude,
    qa: QA,
    clock: Clock,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    qa.meanwhile = partial(clock.lasts, 60)
    works = takes(claude, asks)
    monkeypatch.setattr('deepgym.factory.builder.wait_for_enter', lambda: None)
    monkeypatch.setattr(
        'deepgym.factory.builder_steps.run_cli',
        lambda argv, workspace, *_, **__: CompletedProcess(argv, works(workspace)[0]),
    )

    assert _cli('build', str(claude.source), '--agent', 'claude', '--out', str(claude.out)) == 0

    assert qa.ran and not _said(capsys)


def test_it_says_nothing_of_one_that_a_stop_has_ended(
    claude: Claude, qa: QA, clock: Clock, capsys: pytest.CaptureFixture[str]
) -> None:
    begun = threading.Event()

    def until_the_stop() -> None:
        clock.lasts(60)
        begun.set()
        while not runs_here.get().cut_off:
            time.sleep(0.01)

    qa.meanwhile = until_the_stop
    asking = threading.Thread(target=asks_in_vain, args=(claude.out,))
    claude.works = [takes(claude, lambda _: [asking.start(), begun.wait(WAIT_SECONDS)], stopped)]

    assert claude.built() == 130

    asking.join()
    (line,) = _said(capsys)
    assert ' has begun, ' in line


def _ends(*names: str, details: str = '') -> QAReport:
    """A report on checks with these *names* that failed, and one that could not decide."""
    failed = [QACheck(name=name, status='fail', details=details) for name in names]
    return QAReport.from_run('g', [QACheck(name='o', status='inconclusive', details=''), *failed])


def _tells(clock: Clock, *checks: tuple[float, QAReport]) -> None:
    """Make these *checks*, each of so many seconds and with this report."""
    left = iter(checks)

    def gate() -> QAReport:
        seconds, report = next(left)
        clock.lasts(seconds)
        return report

    told = Told(gate, 'e2b')
    for _ in checks:
        told()


def test_it_names_the_time_of_the_last_check_that_tried_everything(
    clock: Clock, capsys: pytest.CaptureFixture[str]
) -> None:
    _tells(
        clock,
        (45, _ends('controls')),
        (619, _ends(MUTANTS_CHECK)),
        (12, _ends('controls')),
        (3600, a_report('pass')),
        (11, a_report('pass')),
    )

    said = _said(capsys)
    assert [line.partition('--mode e2b. ')[2] for line in said[::2]] == [
        _MANY,
        _MANY,
        'The last whole check took 10 min 19 s.',
        'The last whole check took 10 min 19 s.',
        'The last whole check took 60 min 0 s.',
    ]
    lasted = [line.partition(' after ')[2].partition('.')[0] for line in said[1::2]]
    assert lasted == ['45 s', '10 min 19 s', '12 s', '60 min 0 s', '11 s']


@pytest.mark.parametrize(
    ('report', 'line'),
    [
        (_ends('controls', details='\x1b[2Ja.diff passes\x07.\nAnd more.'), '[2Ja.diff passes.'),
        (_ends('controls', details='a word ' * 99), f'{"a word " * 26}a ...'),
        (_ends('controls', MUTANTS_CHECK, details='Two.'), 'Two.'),
    ],
    ids=['what moves a cursor', 'many words', 'the first of two'],
)
def test_it_gives_the_first_words_of_what_did_not_hold(
    report: QAReport, line: str, clock: Clock, capsys: pytest.CaptureFixture[str]
) -> None:
    _tells(clock, (30, report))

    end = f'09:31 Check 1 failed after 30 s. controls: {line} The build goes on.'
    assert _said(capsys)[1] == end


def test_one_of_less_than_ten_seconds_has_no_line_and_no_number(
    clock: Clock, capsys: pytest.CaptureFixture[str]
) -> None:
    _tells(clock, (9, a_report('pass')), (10, a_report('pass')))

    assert capsys.readouterr().out.splitlines() == [
        '09:31 Check 1 of the gym has begun, with --mode e2b. The last whole check took 9 s.',
        '09:31 Check 1 passed after 10 s. The build goes on.',
    ]


def test_the_first_line_comes_first_if_the_check_ends_just_then(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class Late(threading.Timer):
        """One that has rung already, and that gets to its line only as somebody waits for it."""

        def start(self) -> None:
            """It has started."""

        def join(self, timeout: float | None = None) -> None:
            self.function(*self.args)

    monkeypatch.setattr(threading, 'Timer', Late)

    Told(lambda: a_report('pass'), 'e2b')()

    first, second = _said(capsys)
    assert ' has begun, ' in first and ' passed after ' in second


@pytest.mark.parametrize('lines', [2, 1, 0])
def test_who_reads_a_pipe_has_each_line_at_once_and_may_leave(
    lines: int, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After so many *lines*. The agent gets its report all the same."""
    report, (reader, writer) = a_report('pass'), os.pipe()
    os.set_blocking(reader, False)
    monkeypatch.setattr(sys, 'stdout', os.fdopen(writer, 'w'))

    def read(number: int) -> None:
        if 0 < number <= lines:
            assert os.read(reader, 999).count(b'\n') == 1
        if number == lines:
            os.close(reader)

    def gate() -> QAReport:
        read(0)
        clock.lasts(10)
        read(1)
        return report

    assert Told(gate, 'e2b')() is report
    read(2)
    with contextlib.suppress(BrokenPipeError):
        sys.stdout.close()


@pytest.mark.parametrize('later', [True, False], ids=['later', 'from the start'])
def test_a_closed_output_costs_no_report_either(
    later: bool, clock: Clock, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    with (tmp_path / 'said').open('w') as closed:
        pass
    monkeypatch.setattr(sys, 'stdout', closed if later else None)

    _tells(clock, (10, a_report('pass')))


def test_a_terminal_that_somebody_has_stopped_does_not_hold_the_report(
    clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As with Ctrl-S. A full pipe stands in for it. The lines that it did not take come with the
    next one."""
    reader, writer = os.pipe()
    monkeypatch.setattr(sys, 'stdout', os.fdopen(writer, 'w'))
    os.set_blocking(writer, False)
    with contextlib.suppress(BlockingIOError):
        while os.write(writer, b'\n' * 512):
            pass
    os.set_blocking(writer, True)
    os.set_blocking(reader, False)
    told = Told(lambda: [clock.lasts(10), a_report('pass')][1], 'e2b')
    asking = threading.Thread(target=told, daemon=True)
    with goes_on_unread():  # As in the whole command.
        asking.start()
        asking.join(WAIT_SECONDS)
        held = asking.is_alive()
        os.read(reader, 1 << 20)  # The terminal goes on.
        asking.join()

        told()

    lines = re.findall(r'Check (\d) .*(begun|passed)', os.read(reader, 1 << 20).decode())
    assert not held
    assert lines == [('1', 'begun'), ('1', 'passed'), ('2', 'begun'), ('2', 'passed')]
