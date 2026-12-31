"""A script gets its whole input as it is and through a pipe, however large it is, and need not read
any of it."""

from __future__ import annotations

import hashlib
import os
import sys
import time
from pathlib import Path

import pytest

from deepgym import solution_runtime
from deepgym.solution_runtime import run_solution


def _held() -> int:
    """What a pipe holds here before anybody reads."""
    read_end, write_end = os.pipe()
    os.set_blocking(write_end, False)
    try:
        return os.write(write_end, bytes(1 << 24))
    finally:
        os.close(read_end)
        os.close(write_end)


_HELD = _held()
_INPUTS = {
    'nothing': '',
    'a line': '1 2\n',
    'one byte less than a pipe holds': 'x' * (_HELD - 1),
    'all that it holds': 'x' * _HELD,
    'one byte more': 'x' * (_HELD + 1),
    'half a character more': 'x' * (_HELD - 1) + 'é' * 9,
    'a megabyte': '0123456789' * 100_000,
    'every character': ''.join(chr(n) for n in range(0x11000) if not 0xD800 <= n < 0xE000),
}
_TELLS = """
import hashlib, os, stat, sys

data = sys.stdin.buffer.read()
print(len(data), hashlib.sha256(data).hexdigest(), stat.S_ISFIFO(os.fstat(0).st_mode))
"""


def _script(folder: Path, code: str) -> str:
    (path := folder / 'answer.py').write_text(code)
    return str(path)


def _is_whole(told: str, text: str) -> bool:
    data = text.encode()
    return told == f'{len(data)} {hashlib.sha256(data).hexdigest()} True\n'


@pytest.mark.parametrize('text', _INPUTS.values(), ids=_INPUTS)
def test_a_script_gets_all_of_its_input(tmp_path: Path, text: str) -> None:
    assert _is_whole(run_solution(_script(tmp_path, _TELLS), input=text).stdout, text)


@pytest.mark.skipif(sys.platform != 'linux', reason='only there can a pipe be made smaller')
def test_so_it_does_through_a_pipe_that_holds_less(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Linux gives a user who has many pipes smaller ones."""
    import fcntl

    def give(*args: object, real=solution_runtime._give_input) -> memoryview:
        assert fcntl.fcntl(args[0], fcntl.F_SETPIPE_SZ, 4096) == 4096
        return real(*args)

    monkeypatch.setattr(solution_runtime, '_give_input', give)
    text = '0123456789' * 1000
    assert _is_whole(run_solution(_script(tmp_path, _TELLS), input=text).stdout, text)


_LEAVES = {
    'all of it': '',
    'all of it, which it closes': 'os.close(0)',
    'all but its first line': 'input()',
    'all of it to a program that goes on': 'subprocess.Popen(["sleep", "60"])',
}


@pytest.mark.parametrize('size', [9, 10**6], ids=['small', 'large'])
@pytest.mark.parametrize('leaves', _LEAVES.values(), ids=_LEAVES)
def test_a_script_may_leave_its_input(tmp_path: Path, leaves: str, size: int) -> None:
    script = _script(tmp_path, f'import os, subprocess\n{leaves}\nprint("done")\n')
    began = time.monotonic()
    ran = run_solution(script, input='1\n' + 'x' * size, allow_subprocess=True, timeout=30)
    assert (ran.stdout, ran.returncode) == ('done\n', 0), ran.stderr
    while solution_runtime._inputs and time.monotonic() - began < 30:
        time.sleep(0.01)
    assert not solution_runtime._inputs
    assert time.monotonic() - began < 30
