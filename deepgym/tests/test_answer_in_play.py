"""The host learns from any process of the verifier that the answer is in play, wherever that one's
stdout leads."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from typing import IO

import pytest

from deepgym import Action, DeepGym, MultiTurnEnvironment
from deepgym.exceptions import VerifierError
from deepgym.judge import RUNTIME_SOURCE
from deepgym.sandbox import has_verdict, judge_verdict
from deepgym.verifier_template import prepare_verifier
from tests.test_what_an_answer_prints import (
    _ENDS,
    _IN_A_FORK,
    _INTO_A_FILE,
    _OWN_STDOUT_AWAY,
    _THROUGH_A_TEE,
    _VERIFIER,
    _WAYS,
    _env,
    _only_linux,
)

_MARK = 'f1' * 16  # as real ones, no part of another word
_ON_A_MAC_TOO = {*_OWN_STDOUT_AWAY, 'in a terminal'}
_THROUGH_TWO_PROGRAMS = """
    last = subprocess.Popen(['cat'], stdin=subprocess.PIPE)
    first = subprocess.Popen(['cat'], stdin=subprocess.PIPE, stdout=last.stdin)
    os.dup2(first.stdin.fileno(), 1)
    {runs}
"""
_AND_A_COPY = f"""
    before = os.dup(1)
{_THROUGH_A_TEE}
"""
_WITHOUT_STAT = """
    mock.patch('os.stat', side_effect=ValueError).start()
    open(path).close()
"""


@pytest.mark.parametrize(
    'starts',
    [
        'subprocess.run(start)',
        'run(path)',
        'in_a_worker(path, "fork")',
        'in_a_worker(path, "spawn")',
        'in_a_program(path)',
        pytest.param(_WITHOUT_STAT, id='without os.stat'),
        *(
            pytest.param(way, id=name, marks=() if name in _ON_A_MAC_TOO else _only_linux)
            for name, way in _WAYS.items()
        ),
    ],
)
def test_the_host_learns_that_the_answer_was_in_play(local_dg: DeepGym, starts: str) -> None:
    """It takes a verifier that is killed for a failure of the machine otherwise."""
    way = f'    {starts.strip()}\n    os.kill(os.getpid(), 9)'
    result = local_dg.run(_env(way), 'print(42)')
    assert (result.score, result.error_type) == (0.0, 'solution_error')


@pytest.mark.parametrize('ends', ['os._exit(0)', 'os.kill(os.getpid(), 9)'])
@pytest.mark.parametrize(
    'runs',
    [
        'subprocess.run(start, stdout=subprocess.PIPE)',
        pytest.param('in_a_program(path)', marks=_only_linux),
        pytest.param('os.fork() or os.execv(start[0], start); os.wait()', marks=_only_linux),
    ],
)
@pytest.mark.parametrize(
    'through',
    [_THROUGH_A_TEE, _THROUGH_TWO_PROGRAMS, pytest.param(_AND_A_COPY, marks=_only_linux)],
    ids=['a tee', 'two programs', 'a tee, and a copy'],
)
def test_a_program_that_prints_for_the_host_is_as_good_as_its_stdout(
    local_dg: DeepGym, through: str, runs: str, ends: str
) -> None:
    """Without a verdict the answer gets a 0 then, as it does without the program."""
    way = f'{through.format(runs=runs).rstrip()}\n    {ends}'
    result = local_dg.run(_env(way), 'print(42)')
    assert (result.score, result.error_type) == (0.0, 'solution_error')


@pytest.mark.parametrize('way', ['into a file', pytest.param('fork and exec', marks=_only_linux)])
def test_a_verifier_that_ends_by_itself_without_a_verdict_has_none(
    local_dg: DeepGym, way: str
) -> None:
    """It may have printed one where nobody can tell it from the answer's words."""
    with pytest.raises(VerifierError, match='did not produce valid JSON') as raised:
        local_dg.run(_env(f"{_WAYS[way].rstrip()}\n    print('done')\n    sys.exit()"), 'print(42)')
    assert "stdout: 'looking at it done'" in str(raised.value)


def _a_step_that(ends: str) -> tuple[MultiTurnEnvironment, Action]:
    """A session whose step verifier starts the answer in a fork and *ends*, and that answer."""
    starts = _IN_A_FORK.format(runs='os.execv(sys.executable, [sys.executable, "answer.py"])')
    env = MultiTurnEnvironment(
        task='t',
        timeout_per_step=2,
        step_verifier_code=f'import os, sys, time\n{textwrap.dedent(starts)}{ends}\n',
        final_verifier_code='',
    )
    return env, Action(action_type='write_file', path='answer.py', content='print(42)')


@_only_linux
def test_nor_has_a_step_of_a_session(local_dg: DeepGym) -> None:
    env, writes = _a_step_that("print('done')")
    with local_dg.session(env) as session:
        session.start()
        with pytest.raises(VerifierError, match="unparseable at step 1: 'done'"):
            session.step(writes)


@pytest.mark.parametrize('at', [0, 1, 12, 30, 31])
def test_what_told_the_host_is_no_part_of_what_was_printed(at: int) -> None:
    """It can come while a `tee` writes the verdict in two pieces."""
    line = '{"score": 1.0, "passed": true}\n'
    printed = f'{line[:at]}{_MARK}:past{line[at:]}'
    assert has_verdict(printed)
    assert judge_verdict(printed, '', 0, _MARK).verifier_result.score == 1.0


@_only_linux
@pytest.mark.parametrize(
    ('ends', 'error_type'),
    [
        ('print(float(text == "42\\n"))', None),
        ('os.kill(os.getpid(), 9)', 'solution_error'),
        ('time.sleep(30)', 'solution_timeout'),
    ],
    ids=['prints a number', 'is killed', 'hangs'],
)
def test_a_session_learns_of_it_too(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch, ends: str, error_type: str | None
) -> None:
    monkeypatch.setattr('deepgym.session.DEADLINE_GRACE_S', 0)
    env, writes = _a_step_that(ends)
    with local_dg.session(env) as session:
        session.start()
        assert session.step(writes).reward == float(error_type is None)
        assert (session.step_verdict or {}).get('error_type') == error_type


@pytest.mark.parametrize(
    ('program', 'error_type'),
    [
        ('os.execv(start[0], start)', 'solution_error'),
        ('os.closerange(3, 99); os.execv(start[0], start)', 'solution_error'),
        ('os.environ["PATH"] = "/nowhere:/bin"; os.execlp("sh", *start)', 'solution_error'),
        ('os.execv("/nowhere/python", start)', 'runtime_error'),
        ('os.execv(start[0], start[:1] + ["-c", "print(42)"])', 'runtime_error'),
        ('os.fork() and os.wait() or os.execv(start[0], start)', 'runtime_error'),
    ],
    ids=['it', 'nothing else open', 'by PATH', 'not there', 'another program', 'a fork of its own'],
)
def test_a_crash_after_a_fork_is_the_answers_if_it_has_become_that(
    local_dg: DeepGym, program: str, error_type: str
) -> None:
    runs = f'with contextlib.suppress(OSError): {program}'
    way = _IN_A_FORK.format(runs=runs) + '\n    raise RuntimeError(text)'
    result = local_dg.run(_env(way), 'print(42)')
    assert (result.has_verdict, result.error_type) == (error_type == 'solution_error', error_type)


@_only_linux
@pytest.mark.parametrize('consults', ['open(path).read()', 'run(path)'])
def test_no_way_to_the_host_stays_open(local_dg: DeepGym, consults: str) -> None:
    """Code of the answer's may run in the same process later."""
    runs = f"""{consults}
        for fd in os.listdir('/dev/fd'):
            with contextlib.suppress(OSError):  # The folder itself is closed by now.
                assert not os.path.samestat(os.stat(int(fd)), host)
        os.write(1, b'none')"""
    way = f"""
    host = os.stat(1)
{_IN_A_FORK.format(runs=runs)}
    text = '42\\n' if text.endswith('none') else ''
"""
    assert local_dg.run(_env(way), 'print(42)').score == 1.0


def _starts_two(
    folder: Path,
    stdout: int | IO[str] | None,
    says: str = 'pass',
    way: str = 'fork and exec',
    stdin: int | None = None,
) -> subprocess.Popen[str]:
    """A verifier at work that *says* something and then starts the answer twice, in one *way*, a
    name or the code. Without *stdout* it has none."""
    (folder / 'deepgym_solution.py').write_text(RUNTIME_SOURCE)
    (answer := folder / 'solution.py').write_text('print(42)')
    code = _VERIFIER.format(way=_WAYS.get(way, way))
    code = code.replace('return printed', f'{says}; printed_by(path); return printed')
    (script := folder / 'verifier.py').write_text(prepare_verifier(code))
    told = {'DEEPGYM_CONSULTED': _MARK, 'DEEPGYM_LIMIT': '60', 'DEEPGYM_POLICY_DIR': str(folder)}
    closed = ('sh', '-c', 'exec "$@" >&-', 'sh') if stdout is None else ()
    argv = [*closed, sys.executable, script, answer]
    return subprocess.Popen(argv, env=os.environ | told, stdin=stdin, stdout=stdout, text=True)


@_only_linux
def test_the_host_is_told_however_late_it_reads(tmp_path: Path) -> None:
    fills = 'os.write(1, b"x" * 65536)'
    with _starts_two(tmp_path, subprocess.PIPE, fills) as run:
        time.sleep(0.5)  # The pipe is full by then.
        assert run.stdout.read().count(f'{_MARK}:past') == 2
    assert run.returncode == 0


@_only_linux
def test_in_a_file_what_two_processes_print_follows_each_other(tmp_path: Path) -> None:
    """The judge of an exported Harbor task prints into one."""
    with open(tmp_path / 'out', 'w+') as out:
        assert _starts_two(tmp_path, out, 'sys.stdout.flush()').wait() == 0
        out.seek(0)
        told, own = f'{_MARK}:past' * 2, f'{{"deepgym_mark": "{_MARK[::-1]}", '
        assert out.read().startswith(f'looking at it {told}\n{own}')


@pytest.mark.parametrize(
    ('way', 'says'),
    [
        ('into a file', 'pass'),
        ('run_solution, into a file', 'open(path).close()'),  # Only the runtime tells it later.
    ],
)
@pytest.mark.parametrize('stdin_too', [False, True])
def test_a_descriptor_of_its_own_leads_to_a_host_that_has_no_path(
    tmp_path: Path, way: str, says: str, stdin_too: bool
) -> None:
    """A socket has none, nor has a pipe on a Mac. One of another user's may not be opened."""
    host, stdout = socket.socketpair()
    with host, stdout:
        end = stdout.fileno()
        run = _starts_two(tmp_path, end, says, way, stdin=end if stdin_too else None)
        stdout.close()
        assert f'{_MARK}:past' in host.makefile().read()
    assert run.wait() == 0


@_only_linux
def test_a_begun_line_ends_also_if_nobody_can_tell_the_host(tmp_path: Path) -> None:
    """The fork has closed what leads to it, and a socket has no path."""
    starts = 'os.fork() or (os.closerange(3, 99), os.execv(start[0], start)); os.wait()'
    way = _INTO_A_FILE.format(runs=f"os.write(1, b'It is '); {starts}")
    way += "    text = text.splitlines()[-1] + '\\n'\n"
    host, stdout = socket.socketpair()
    with host, stdout, _starts_two(tmp_path, stdout.fileno(), way=way):
        stdout.close()
        printed = host.makefile().read()
    assert f'{_MARK}:past' not in printed
    assert '"score": 1.0' in printed


@pytest.mark.parametrize('mmap', ['raise ImportError', 'A = "module of the verifier\'s own"'])
def test_a_python_without_mmap_gives_a_verdict_too(tmp_path: Path, mmap: str) -> None:
    """Debian's python3-minimal is one."""
    (tmp_path / 'mmap.py').write_text(mmap)
    with _starts_two(tmp_path, subprocess.PIPE) as run:
        assert '"score": 1.0' in run.stdout.read()
    assert run.returncode == 0


@pytest.mark.parametrize('way', ['fork and exec', 'run_solution in a fork'])
def test_no_file_is_taken_for_a_stdout_that_was_closed(tmp_path: Path, way: str) -> None:
    """A number that is gone at the look can be another thread's file a moment later."""
    (folder := tmp_path / 'run').mkdir()
    opens = f'sys.stdout, file, real = open(os.devnull, "w"), open("{tmp_path}/it", "w"), os.stat'
    gone = 'os.stat = lambda it, **more: real(-1 if it == file.fileno() else it, **more)'
    way = _WAYS[way] + _ENDS  # Nobody sees what such a verifier prints, so its lines end there.
    assert _starts_two(folder, None, f'{opens}; {gone}', way).wait(timeout=60) == 0
    assert (tmp_path / 'it').read_text() == ''


def test_a_host_that_has_gone_holds_no_verifier_up(tmp_path: Path) -> None:
    os.mkfifo(pipe := tmp_path / 'pipe')
    host = os.open(pipe, os.O_RDONLY | os.O_NONBLOCK)
    with open(pipe, 'w') as stdout:
        os.close(host)
        assert _starts_two(tmp_path, stdout).wait(timeout=60) != 0
