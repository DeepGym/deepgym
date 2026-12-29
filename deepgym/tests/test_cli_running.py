"""What a command shows of the runs that it waits for."""

from __future__ import annotations

import io
import os
import re
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from deepgym.cli_running import Running


class _Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True

    def row(self) -> str:
        """The row that a person sees: each text from the left, over what stood there."""
        row = ''
        for text in self.getvalue().split('\r'):
            row = text + row[len(text) :]
        return row.rstrip()


@pytest.fixture
def terminal(monkeypatch: pytest.MonkeyPatch) -> _Terminal:
    monkeypatch.setenv('TERM', 'xterm')
    monkeypatch.setenv('COLUMNS', '80')
    return _Terminal()


def _until(there: Callable[[], bool]) -> None:
    end = time.monotonic() + 20
    while not there():
        assert time.monotonic() < end
        time.sleep(0.01)


def test_a_file_has_a_line_for_each_run_when_it_starts(tmp_path: Path) -> None:
    file = tmp_path / 'out.txt'
    with file.open('w') as out:
        running = Running(out)
        with running('mine/two.py'):
            first = file.read_text()
            with running('mine/a\nb.py'):
                both = file.read_text()

    when = r'\d{4}-\d\d-\d\d \d\d:\d\d:\d\d UTC\n'
    assert re.fullmatch(rf'Running mine/two\.py since {when}', first)
    assert re.fullmatch(rf'Running mine/a\\nb\.py since {when}', both[len(first) :])
    assert file.read_text() == both


def test_a_terminal_has_one_line_that_renews_itself_and_goes(terminal: _Terminal) -> None:
    running = Running(terminal)
    time_there = r'\(0:00:(?!00)\d\d\)'  # A second or more.

    with running('a'):
        assert terminal.row() == 'Running a (0:00:00)'
        _until(lambda: re.fullmatch(f'Running a {time_there}', terminal.row()))
        with running('b'):
            assert terminal.row().endswith('), b (0:00:00)')
            both = f'Running a {time_there}, b {time_there}'
            _until(lambda: re.fullmatch(both, terminal.row()))
        assert re.fullmatch(f'Running a {time_there}', terminal.row())
    assert terminal.row() == ''

    with running('c'):  # In the second in which the last one ended.
        _until(lambda: re.fullmatch(f'Running c {time_there}', terminal.row()))
    assert terminal.row() == '' and '\n' not in terminal.getvalue()


@pytest.mark.parametrize(
    ('columns', 'row'), [('30', 'Running a_rather_long_name...'), ('2', '...')]
)
def test_a_line_that_is_too_long_for_the_terminal_is_cut(
    terminal: _Terminal, monkeypatch: pytest.MonkeyPatch, columns: str, row: str
) -> None:
    """What is too much would stand on the next row, and a new row would come each second."""
    monkeypatch.setenv('COLUMNS', columns)

    with Running(terminal)('a_rather_long_name/off_by_one.py'):
        assert terminal.row() == row


def test_a_terminal_without_a_size_has_the_whole_line(
    terminal: _Terminal, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr('shutil.get_terminal_size', lambda: os.terminal_size((0, 0)))
    with Running(terminal)('mine/two.py'):
        assert terminal.row() == 'Running mine/two.py (0:00:00)'


def test_a_wide_letter_takes_two_columns(terminal: _Terminal) -> None:
    chinese = '\u7b54'
    with Running(terminal)(chinese * 40):  # In 80 columns.
        assert terminal.row() == f'Running {chinese * 34}...'


def test_a_terminal_that_cannot_go_back_in_a_line_gets_lines(
    terminal: _Terminal, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('TERM', 'dumb')

    with Running(terminal)('a'):
        assert re.fullmatch('Running a since .* UTC\n', terminal.getvalue())


def test_the_line_stays_as_it_is_once_the_command_ends(terminal: _Terminal) -> None:
    running = Running(terminal)
    with running('a'):
        running.end()

    assert terminal.row() == 'Running a (0:00:00)'


def test_a_closed_output_gets_nothing() -> None:
    """Python has None for it, as where a scheduler starts a command without one."""
    with Running(None)('a') as entered:
        assert entered is None


@pytest.mark.parametrize('kind', [_Terminal, io.StringIO])
def test_output_that_is_gone_costs_no_run(
    terminal: _Terminal, monkeypatch: pytest.MonkeyPatch, kind: type[io.StringIO]
) -> None:
    out, done = kind(), []

    def gone(_: str) -> int:
        raise BrokenPipeError

    monkeypatch.setattr(out, 'write', gone, raising=False)

    with Running(out)('a'):
        done.append('a')

    assert done == ['a']
