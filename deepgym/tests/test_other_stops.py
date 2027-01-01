"""SIGTERM, and the hangup of a terminal that closes, end a command as Ctrl-C does: the sandboxes
that it has open end with it."""

from __future__ import annotations

import json
import os
import pty
import select
import signal
import subprocess
import termios
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from deepgym.factory.scaffold import scaffold
from tests.test_ctrl_c import _LONG_S, _running, _runs, _until

_EXITS = {'SIGHUP': -1, 'SIGINT': 130, 'SIGTERM': -15}
"""A shell shows the first and the last as 129 and 143."""
# A command whose sandboxes take argv[1] seconds to delete, and whose judges never end.
_COMMAND = f"""
import os, sys
from pathlib import Path
sys.path.insert(0, {str(Path(__file__).parents[1])!r})
os.environ |= {{'PATH': f'bin:{{os.environ["PATH"]}}', 'ANTHROPIC_API_KEY': 'not-a-real-key'}}
deletes_s = float(sys.argv.pop(1))
from deepgym import screen_ready, screen_runner
from deepgym.cli import main
from deepgym.factory import builder, host_cli
from deepgym.models import Environment
from tests.slow_provider import SlowProvider
SlowProvider(Path.cwd(), deletes_s=deletes_s).stand_in()
env = Environment(task='t', verifier_code='return 1.0')
screen_ready.lacking = lambda *args, **options: (None, None)
screen_runner.make_runner = lambda dg, *args, **options: lambda *task: dg.run(env, '1')
builder.check_ready = lambda *args: ''
builder.check_node = lambda *args: None
host_cli.check_cli = lambda *args: '2.1.352'
main()
"""


# The agents of a build: one copies a gym, and one stays in a terminal that it has changed.
_COPIES = 'cp -R {folder}/gym envs/gym'
_STAYS = 'stty raw -echo; echo $$ > {folder}/agent; touch {folder}/judges/none; exec sleep 600'


def _words(command: str, folder: Path) -> list[str]:
    """The *command* for a gym in *folder*. 'build' has no terminal, and 'build in one' has."""
    gym = scaffold('gym', 'function', folder)
    (answers := folder / 'answers').mkdir()
    for number in range(2):
        (answers / f'{number}.py').write_text('x = 1')
    (agent := folder / 'bin/claude').parent.mkdir()
    does = _COPIES if command == 'build' else _STAYS
    agent.write_text(f'#!/bin/sh\n{does.format(folder=folder)}\n')
    agent.chmod(0o755)
    build = ['build', str(answers / '0.py'), '--agent', 'claude']
    verifier = str(gym / 'verifier.py')
    words = {
        'run': ['run', str(gym), '--solution', str(answers / '0.py')],
        'run-batch': [
            'run-batch',
            '--task=t',
            '--verifier',
            verifier,
            '--solutions-dir',
            str(answers),
        ],
        'screen': ['screen', str(gym), '--model', 'x', '--attempts', '2', '--skip-start-state'],
        'build': [*build, '--headless'],
        'build in one': build,
    }
    return [*words.get(command, [command, str(gym)]), '--mode', 'docker']


@contextmanager
def _at_work(
    command: str, folder: Path, before: str = '', deletes_s: float = 0.5, **options: int
) -> Iterator[subprocess.Popen[str]]:
    """The *command* with a judge at work in a sandbox, which is a file in *folder*/has. The code
    *before* it runs first."""
    words = _words(command, folder)
    with _running(folder, before + _COMMAND, str(deletes_s), *words, **options) as process:
        _until(lambda: [*folder.glob('judges/*')] or process.poll() is not None)
        yield process


@pytest.mark.parametrize(
    ('command', 'stop'),
    [
        ('run', 'SIGHUP'),
        ('run-batch', 'SIGTERM'),
        ('check', 'SIGHUP'),
        ('qa', 'SIGTERM'),
        ('screen', 'SIGHUP'),
        ('build', 'SIGTERM'),
    ],
)
def test_no_sandbox_is_left(command: str, stop: str, tmp_path: Path) -> None:
    """Each comes twice: bash passes on the hangup of its terminal, and the system sends one more.
    ``timeout`` sends SIGTERM to all that it started, and ``uv run`` passes that on."""
    with _at_work(command, tmp_path) as process:
        for _ in range(2):
            process.send_signal(getattr(signal, stop))
            time.sleep(0.001)
        said = process.communicate(timeout=_LONG_S)[1]

    assert process.returncode == _EXITS[stop], said
    assert '\nInterrupted. Deleting ' in said and 'Ended at once' not in said
    assert [*tmp_path.glob('deletes/*')] and not [*tmp_path.glob('has/*')]
    for build in tmp_path.glob('.deepgym/builds/*.json'):
        record = json.loads(build.read_text())
        assert (record['status'], record['exit_code']) == ('interrupted', 143)


def test_a_terminal_that_closes_leaves_none_either(tmp_path: Path) -> None:
    """What the command writes fails from then on."""
    terminal, its_end = pty.openpty()
    with _at_work('screen', tmp_path, terminal=its_end) as process:
        os.close(its_end)
        os.close(terminal)
        process.wait(_LONG_S)

    assert process.returncode == _EXITS['SIGHUP'] and not [*tmp_path.glob('has/*')]


def test_a_terminal_works_as_before_once_the_agent_in_it_is_ended(tmp_path: Path) -> None:
    """One that is killed can't put it back. Ctrl-C there is the agent's own to hear."""
    terminal, its_end = pty.openpty()
    before = termios.tcgetattr(terminal)

    def ends() -> bool:
        while select.select([terminal], [], [], 0)[0] and os.read(terminal, 4096):
            pass  # On macOS the command waits until what it wrote is read.
        return process.poll() is not None

    os.write(terminal, b'\n')  # Enter starts the agent.
    with _at_work('build in one', tmp_path, terminal=its_end) as process:
        assert termios.tcgetattr(terminal) != before
        process.send_signal(signal.SIGTERM)
        _until(ends)

    assert process.returncode == _EXITS['SIGTERM']
    assert not _runs(int((tmp_path / 'agent').read_text()))
    assert termios.tcgetattr(terminal) == before
    os.close(terminal)
    os.close(its_end)


def test_under_nohup_a_command_goes_on(tmp_path: Path) -> None:
    nohup = 'import signal; signal.signal(signal.SIGHUP, signal.SIG_IGN)'
    with _at_work('screen', tmp_path, before=nohup) as process:
        process.send_signal(signal.SIGHUP)
        time.sleep(0.5)
        assert process.poll() is None and not [*tmp_path.glob('deletes/*')]


@pytest.mark.parametrize(
    ('first', 'second', 'at_once'),
    [
        ('SIGTERM', 'SIGTERM', True),
        ('SIGHUP', 'SIGTERM', True),
        ('SIGTERM', 'SIGINT', True),
        ('SIGHUP', 'SIGHUP', False),
        ('SIGINT', 'SIGHUP', False),
    ],
)
def test_a_second_one_ends_it_at_once_but_no_hangup_does(
    first: str, second: str, at_once: bool, tmp_path: Path
) -> None:
    """A shell that takes long to end sends its second hangup late, and nobody has asked for more
    than the first."""
    with _at_work('run', tmp_path, deletes_s=2) as process:
        process.send_signal(getattr(signal, first))
        _until(lambda: [*tmp_path.glob('deletes/*')])
        time.sleep(0.2)
        process.send_signal(getattr(signal, second))
        said = process.communicate(timeout=_LONG_S)[1]

    assert process.returncode == _EXITS[first]
    assert ('Ended at once.\nThese sandboxes may still run: ' in said) == at_once
    assert bool([*tmp_path.glob('has/*')]) == at_once


@pytest.mark.parametrize('waits', [False, True], ids=['', 'for a thread'])
def test_a_late_hangup_cuts_off_no_exit_handler(waits: bool, tmp_path: Path) -> None:
    """That of E2B deletes what is left there. A Ctrl-C or a SIGTERM ends Python at once then."""
    program = f"""
import atexit, signal, threading, time
from deepgym import cli_interrupt
from deepgym.worker_pool import ctrl_c_does

@atexit.register
def last():
    with ctrl_c_does(signal.SIG_DFL):
        signal.raise_signal(signal.SIGHUP)
        print('all is deleted', signal.getsignal(signal.SIGTERM) is signal.SIG_DFL)

if {waits}:
    threading.Thread(target=time.sleep, args=[600]).start()
with cli_interrupt.stops_are_ctrl_c():
    try:
        signal.raise_signal(signal.SIGHUP)
    except KeyboardInterrupt:
        cli_interrupt.end()
"""
    with _running(tmp_path, program) as process:
        said = process.communicate(timeout=_LONG_S)[0]

    assert (process.returncode, said) == (_EXITS['SIGHUP'], 'all is deleted True\n')
