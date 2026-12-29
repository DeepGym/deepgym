"""What a program printed is there once it has ended, whatever it left running."""

import asyncio
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from deepgym import process_output
from deepgym.process_output import Printed, output_of
from tests.test_left_processes import _ending_it, _leaves

_LOOKS = pytest.mark.parametrize('look', [0, 0.1], ids=['nothing-read-before', 'read-as-it-comes'])


def _started(*command: str, **variables: str) -> subprocess.Popen[str]:
    return subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors='replace',
        env={**os.environ, **variables},
        start_new_session=True,
    )


@_LOOKS
def test_the_last_that_a_program_prints_counts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, look: float
) -> None:
    monkeypatch.setattr(process_output, '_LOOK_S', look)
    # Its group has ended, so the number may be another program's by now.
    monkeypatch.setattr(process_output, 'ask_to_end', lambda group: pytest.fail('a signal'))
    pid_file = tmp_path / 'pid'
    prints = 'os.write(1, b"x" * 9999 + b"\\xff"); os.write(2, b"end")'
    program = _leaves(['sleep', '20'], prints, start_new_session=True)
    with _ending_it(pid_file):
        leader = _started(sys.executable, '-c', program, PID_FILE=str(pid_file))
        assert output_of(leader, 30) == ('x' * 9999 + '\ufffd', 'end')
    assert leader.stdout.closed and leader.stderr.closed


def test_a_program_that_ends_just_after_a_look_may_have_closed_its_output() -> None:
    leader = _started('sh', '-c', 'echo out; echo err >&2; exec >&- 2>&-; sleep 0.5')
    leader.poll = leader.wait  # that look comes as it ends
    assert output_of(leader, 30) == ('out\n', 'err\n')


@_LOOKS
@pytest.mark.parametrize('lives_on', [False, True])
def test_a_program_may_close_one_output_before_it_ends(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, lives_on: bool, look: float
) -> None:
    monkeypatch.setattr(process_output, '_LOOK_S', look)
    readers = []
    monkeypatch.setattr(threading.Thread, 'start', lambda reader: readers.append(reader))
    pid_file = tmp_path / 'pid'
    prints = 'os.write(1, b"out"); os.close(1); os.write(2, b"err")'
    options = {'stdout': subprocess.DEVNULL, 'start_new_session': True}
    with _ending_it(pid_file):
        program = _leaves(['sleep', '20'], prints, **options)
        leader = _started(sys.executable, '-c', program, PID_FILE=str(pid_file))
        assert output_of(leader, 30, lives_on=lives_on) == ('out', 'err')
    assert bool(readers) == lives_on
    for reader in readers:  # the closed output has one too, if no look came before the end
        reader.run()  # and it ends, as nothing holds an output any more
    assert leader.stdout.closed and leader.stderr.closed


async def test_the_loop_reads_what_is_printed_until_nothing_holds_the_pipe() -> None:
    before = os.listdir('/dev/fd')
    with Printed() as unused:  # by a program that couldn't start
        pass
    assert unused.end.closed and os.listdir('/dev/fd') == before
    for _ in range(2):  # the second pipe gets the numbers of the first
        with Printed() as printed:
            end, sent = printed.end.fileno(), 0
            os.set_blocking(end, False)
            for _ in range(9):  # raises once the pipe is full
                sent += os.write(end, b'x' * 99_999)
                await asyncio.sleep(0.01)
            os.write(end, b'\xff')
            assert printed.is_held() and printed.text() == 'x' * sent + '\ufffd'
            os.write(end, b'.')
            printed.end.close()
            assert printed.text() == 'x' * sent + '\ufffd.' and not printed.is_held()
            assert not asyncio.get_running_loop().remove_reader(printed._pipe)  # it isn't called on
        assert os.listdir('/dev/fd') == before
