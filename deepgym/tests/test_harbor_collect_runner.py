"""The program that runs a Harbor task's collect hooks in the agent's sandbox, on this machine as
that sandbox. It ends what the hooks started, and that needs Linux."""

from __future__ import annotations

import json
import shlex
import subprocess
import sys
import time
from pathlib import Path

import pytest

from deepgym.harbor import collect_runner
from deepgym.harbor.collect import _reports
from deepgym.harbor.collect_runner import KEPT_BYTES
from deepgym.sandboxes import ExecResult

pytestmark = pytest.mark.skipif(sys.platform != 'linux', reason='needs Linux: prctl and /proc')


def ran(folder: Path, *commands: str, timeout: float = 20) -> list[dict[str, object]]:
    """What the program says of *commands*, run in *folder* on a machine that greets each shell."""
    hooks = [
        {'argv': ['bash', '-c', command], 'cwd': str(folder), 'timeout': timeout}
        for command in commands
    ]
    runner = [sys.executable, '-I', '-S', collect_runner.__file__, json.dumps(hooks)]
    greeted = ['sh', '-c', f'printf "Welcome to "; {shlex.join(runner)} && printf bye']
    done = subprocess.run(
        greeted, input='not for a hook', capture_output=True, text=True, check=True, timeout=60
    )
    assert not done.stderr
    reports = _reports(ExecResult(done.returncode, done.stdout), len(commands))
    return [report.model_dump() for report in reports]


def alive(pid: int) -> bool:
    """Whether a process of this number is there."""
    return Path(f'/proc/{pid}').exists()


def test_each_runs_in_its_turn_and_says_how_it_ended(tmp_path: Path) -> None:
    said = ran(tmp_path, 'echo one > a; echo out; echo err >&2; exit 3', 'cat; cat a; echo two')
    assert said == [
        {'exit_code': 3, 'output': 'out\nerr\n', 'size': 8},
        {'exit_code': 0, 'output': 'one\ntwo\n', 'size': 8},
    ]


def test_the_end_of_a_long_output_is_kept_and_its_size(tmp_path: Path) -> None:
    (said,) = ran(tmp_path, 'head -c 3000000 /dev/zero | tr "\\0" x; echo the end')
    assert said['size'] == 3_000_008
    assert len(str(said['output'])) == KEPT_BYTES and str(said['output']).endswith('xthe end\n')


def test_one_is_stopped_at_its_limit_with_its_children_and_the_next_one_runs(
    tmp_path: Path,
) -> None:
    began = time.monotonic()
    slow = 'echo begun; sleep 30 & echo $! > child; wait; echo late > late'
    # Until the runner ends, a killed child of the first may still be listed, as a zombie.
    looks = 'ls; grep "State:.[^ZX]" /proc/$(cat child)/status 2> /dev/null || true'
    first, second = ran(tmp_path, slow, looks, timeout=1)
    assert first == {'exit_code': None, 'output': 'begun\n', 'size': 6}
    assert second == {'exit_code': 0, 'output': 'child\n', 'size': 6}
    assert time.monotonic() - began < 10


def test_what_one_leaves_running_serves_the_next_and_ends_with_the_last(tmp_path: Path) -> None:
    leaves = 'sleep 60 & echo $! > near; setsid sleep 60 > /dev/null 2>&1 & echo $! > far'
    asks = 'kill -0 $(cat near) && kill -0 $(cat far) && echo both'
    began = time.monotonic()
    first, second = ran(tmp_path, leaves, asks)
    assert (first['exit_code'], second['output']) == (0, 'both\n')
    assert time.monotonic() - began < 10
    assert not any(alive(int((tmp_path / name).read_text())) for name in ('near', 'far'))


@pytest.mark.parametrize('command', ['true', 'a null \0 byte'])
def test_one_that_cannot_start_is_said_to_have_failed(tmp_path: Path, command: str) -> None:
    folder = tmp_path if '\0' in command else tmp_path / 'gone'
    (said,) = ran(folder, command)
    assert said['exit_code'] == 126 and said['output']
