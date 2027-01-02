"""The Ctrl-C of a terminal goes to every program of a command, also to Docker's CLI. So does the
signal of ``systemctl stop``, wherever the CLI runs."""

from __future__ import annotations

import itertools
import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import pytest

from deepgym import process_groups
from deepgym.exceptions import SandboxError, SandboxUnreachableError
from deepgym.sandbox import wrap_stderr
from deepgym.sandboxes import cli, open_now
from deepgym.sandboxes.docker import DockerContainer

_SRC = Path(__file__).parents[1] / 'src'
_WAIT_S = 60
_DOCKER = """#!/bin/sh
case $1 in
  exec) touch at-work; until [ -e pressed ]; do sleep 0.05; done; echo graded ;;
esac
"""
_COMMAND = """
import signal
import threading
from concurrent.futures import ThreadPoolExecutor
from deepgym.sandboxes.docker import DockerContainer

signal.signal(signal.SIGINT, signal.default_int_handler)  # pytest may have had it ignored.
ready = threading.Event()


def grade():
    ready.wait()  # So that Ctrl-C can't come while this thread is being started.
    return DockerContainer('image').exec('grade')


with ThreadPoolExecutor(1) as pool:
    run = pool.submit(grade)
    try:
        ready.set()
        run.result()
    except KeyboardInterrupt:
        print('interrupted', run.result().output)
"""


@pytest.fixture(autouse=True)
def no_command_for_ever(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stand-in that always ends in the same way could be asked again and again."""
    times = itertools.count(1)

    def watcher() -> subprocess.Popen | None:
        assert next(times) < 50
        return process_groups.watcher_if_any()

    monkeypatch.setattr(cli, 'watcher_if_any', watcher)


def test_ctrl_c_does_not_cut_off_what_grades_an_answer(tmp_path: Path) -> None:
    """It would look like the answer's doing: a score of 0."""
    (docker := tmp_path / 'docker').write_text(_DOCKER)
    docker.chmod(0o755)
    env = {'HOME': str(tmp_path), 'PATH': f'{tmp_path}:/usr/bin:/bin', 'PYTHONPATH': str(_SRC)}
    with subprocess.Popen(
        [sys.executable, '-c', _COMMAND],
        cwd=tmp_path,
        env=env,
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    ) as command:
        end = time.monotonic() + _WAIT_S
        try:
            while not (tmp_path / 'at-work').exists():
                assert command.poll() is None and time.monotonic() < end
                time.sleep(0.02)
            os.killpg(command.pid, signal.SIGINT)
        finally:
            (tmp_path / 'pressed').touch()
        said, _ = command.communicate(timeout=_WAIT_S)

    assert said == 'interrupted graded\n\n'


def test_one_that_it_ends_at_the_start_is_started_again(monkeypatch: pytest.MonkeyPatch) -> None:
    """It hears a terminal's Ctrl-C until it has a session of its own. Another stop can go to each
    program wherever it is, and then the container would stay."""
    ends = {
        'image': [0],
        'run': [0],
        'exec': [-signal.SIGINT, 0],
        'rm': [-signal.SIGINT, 143, 129, 0],
    }

    def run(argv: list[str], **_: object) -> subprocess.CompletedProcess:
        return subprocess.CompletedProcess(argv, ends[argv[1]].pop(0), b'graded', b'')

    monkeypatch.setattr(subprocess, 'run', run)
    monkeypatch.setattr(process_groups, 'STOP_SHOWS_S', 0.1)  # So long it looks for a stop.
    box = DockerContainer('image')

    assert box.exec('grade').exit_code == 0 and box.delete()
    assert not any(ends.values())


def test_a_removal_that_is_already_at_work_is_no_failure(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Docker lists the container until it is gone."""
    refused = b'Error response from daemon: removal of container 1 is already in progress'
    listed = {'Image': 'image', 'State': 'running', 'CreatedAt': ''}

    def run(argv: list[str], **_: object) -> subprocess.CompletedProcess:
        said = json.dumps({'Names': box.id, **listed}).encode() if argv[1] == 'ps' else b''
        return subprocess.CompletedProcess(argv, int(argv[1] == 'rm'), said, refused)

    monkeypatch.setattr(subprocess, 'run', run)
    open_now.add(box := DockerContainer('image'))

    assert box.delete() and not caplog.records
    assert box.id not in open_now.names()  # Those may still run, says the end of a command.


def test_it_ends_what_may_pull_an_image(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    alone = {}

    def run(argv: list[str], **options: object) -> subprocess.CompletedProcess:
        alone[argv[1]] = options['start_new_session']
        return subprocess.CompletedProcess(argv, argv[1] == 'image', b'', b'')

    monkeypatch.setattr(subprocess, 'run', run)
    DockerContainer.build(tmp_path)
    DockerContainer('image').delete()

    assert alone == {'image': True, 'build': False, 'pull': False, 'run': False, 'rm': True}


_JUDGE, _MARK = wrap_stderr('python3 judge.py')
_WHOLE = f'{{"score": 1}}\n{_MARK} '.encode()


def _stop(late: float = 0) -> None:
    """What a stop of everything does to the watcher: at once, or *late* by so many seconds."""
    watcher = process_groups.watcher()
    if late:
        threading.Timer(late, watcher.terminate).start()
    else:
        watcher.terminate()
        watcher.wait(_WAIT_S)


@pytest.mark.parametrize(
    ('code', 'said'),
    [(1, b'context canceled'), (143, b''), (-signal.SIGHUP, b''), (1, b''), (0, b'')],
    ids=['with a word', 'with a code', 'by the signal', 'as usual', 'as if it had worked'],
)
@pytest.mark.parametrize('hit', [True, False])
def test_what_ends_dockers_cli_too_is_no_doing_of_the_container(
    hit: bool, code: int, said: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The CLI of the judge exits as if the answer had ended it. From version 28.2 on it exits with
    0, as if the judge had said nothing."""

    def run(argv: list[str], **_: object) -> subprocess.CompletedProcess:
        if hit and argv[1] == 'exec':
            _stop(late=0 if code in (0, 1) and not said else 0.1)
        if argv[1] == 'exec':
            return subprocess.CompletedProcess(argv, code, b'[]', said)
        return subprocess.CompletedProcess(argv, 0, b'', b'')

    monkeypatch.setattr(subprocess, 'run', run)
    box = DockerContainer('image')
    monkeypatch.setattr(box, '_gone', lambda _: False)
    monkeypatch.setattr(process_groups, 'STOP_SHOWS_S', _WAIT_S if hit else 0.1)

    if hit:
        with pytest.raises(SandboxUnreachableError, match='interrupted'):
            box.exec('grade')
        with pytest.raises(SandboxUnreachableError, match='interrupted'):
            box.upload(b'x', '/judge.py')
    else:
        assert box.exec('grade').exit_code == code
        with pytest.raises(SandboxError, match='Failed to upload') if code else nullcontext():
            box.upload(b'x', '/judge.py')


@pytest.mark.parametrize('hit', [True, False])
@pytest.mark.parametrize(
    ('work', 'given'),
    [
        (lambda box: box.exec(_JUDGE).output, 'the answer runs\n'),
        (lambda box: box.upload_together([(b'', '/a'), (b'', '/b')]), False),
    ],
    ids=['judge', 'files'],
)
def test_what_does_not_say_its_last_line_was_cut_off_if_a_stop_came(
    work: Callable[[DockerContainer], object],
    given: object,
    hit: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Docker's CLI says that it ended well, and the watcher ends a little later."""

    def run(argv: list[str], **_: object) -> subprocess.CompletedProcess:
        if hit and argv[1] == 'exec':
            _stop(late=0.2)
        return subprocess.CompletedProcess(argv, 0, b'the answer runs\n', b'')

    monkeypatch.setattr(subprocess, 'run', run)
    monkeypatch.setattr(process_groups, 'STOP_SHOWS_S', _WAIT_S if hit else 0.1)
    if hit:
        with pytest.raises(SandboxUnreachableError, match='interrupted'):
            work(DockerContainer('image'))
    else:
        assert work(DockerContainer('image')) == given


def test_what_sigint_cuts_off_is_not_done_twice(monkeypatch: pytest.MonkeyPatch) -> None:
    """Up to version 26 it ends Docker's CLI as a terminal's Ctrl-C does before that has a session
    of its own. Here the command was at work in the container, and goes on there."""
    ends = {'image': [0], 'run': [0], 'exec': [-signal.SIGINT, 0]}

    def run(argv: list[str], **_: object) -> subprocess.CompletedProcess:
        if argv[1] == 'exec':
            _stop(late=0.1)
        return subprocess.CompletedProcess(argv, ends[argv[1]].pop(0), b'', b'')

    monkeypatch.setattr(subprocess, 'run', run)
    with pytest.raises(SandboxUnreachableError, match='interrupted'):
        DockerContainer('image').exec('echo once >> file')

    assert ends['exec'] == [0]


def test_one_that_said_all_it_had_to_say_was_not(monkeypatch: pytest.MonkeyPatch) -> None:
    def run(argv: list[str], **_: object) -> subprocess.CompletedProcess:
        if argv[1] == 'exec':
            _stop()
        return subprocess.CompletedProcess(argv, 0, _WHOLE, b'')

    monkeypatch.setattr(subprocess, 'run', run)
    assert DockerContainer('image').exec(_JUDGE).output == _WHOLE.decode()


@pytest.mark.parametrize(
    ('command', 'code', 'printed'),
    [('false', 1, b''), (_JUDGE, 0, _WHOLE), (_JUDGE, 124, b'the answer runs\n')],
    ids=['one that fails', 'a judge', 'a judge whose time is up'],
)
def test_a_command_that_ends_as_usual_waits_for_no_stop(
    command: str, code: int, printed: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    def run(argv: list[str], **_: object) -> subprocess.CompletedProcess:
        return subprocess.CompletedProcess(argv, code if argv[1] == 'exec' else 0, printed, b'')

    monkeypatch.setattr(process_groups, 'STOP_SHOWS_S', _WAIT_S)
    monkeypatch.setattr(subprocess, 'run', run)
    monkeypatch.setattr(DockerContainer, '_gone', lambda *_: False)
    with ThreadPoolExecutor(1) as pool:
        done = pool.submit(DockerContainer('image').exec, command)
        assert done.result(_WAIT_S / 2).exit_code == code  # A wait would take twice as long.


@pytest.mark.parametrize(
    ('what', 'code', 'said'),
    [
        ('ps', 0, b''),
        ('rm', 1, b'Delete "http://x/containers/1?force=1": context canceled'),
        ('rm', -signal.SIGINT, b''),
    ],
)
def test_another_command_that_it_cuts_off_is_run_again(
    what: str, code: int, said: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Docker's CLI up to version 27 ends like this. The container would look gone, or stay."""
    listed = {'Image': 'image', 'State': 'running', 'CreatedAt': ''}
    asked = []

    def run(argv: list[str], **_: object) -> subprocess.CompletedProcess:
        asked.append(argv[1])
        if argv[1] == what and asked.count(what) == 1:
            _stop()
            return subprocess.CompletedProcess(argv, code, b'', said)
        printed = json.dumps({'Names': box.id, **listed}).encode() if argv[1] == 'ps' else b''
        return subprocess.CompletedProcess(argv, 0, printed, b'')

    monkeypatch.setattr(subprocess, 'run', run)
    box = DockerContainer('image')

    assert not box._gone() and box.delete()
    assert asked.count(what) == 2


def test_a_container_whose_start_it_cuts_off_does_not_stay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The daemon goes on with it."""
    asked = []

    def run(argv: list[str], **_: object) -> subprocess.CompletedProcess:
        asked.append(argv[1])
        if argv[1] == 'run':
            said = b'docker: Post "http://x/containers/create": context canceled.'
            return subprocess.CompletedProcess(argv, 125, b'', said)
        return subprocess.CompletedProcess(argv, 0, b'', b'')

    monkeypatch.setattr(subprocess, 'run', run)
    with pytest.raises(SandboxError, match='Failed to start'):
        DockerContainer('image')

    assert asked == ['image', 'run', 'rm', 'rm']


def test_a_container_needs_no_watcher(monkeypatch: pytest.MonkeyPatch) -> None:
    """Python itself may be gone from this machine, as after an update."""
    # Of the look at its image, of its start, and of a command that Ctrl-C ended first.
    ends = iter([0, 0, -signal.SIGINT, 0])
    monkeypatch.setattr(
        subprocess,
        'run',
        lambda argv, **_: subprocess.CompletedProcess(argv, next(ends), b'1', b''),
    )
    monkeypatch.setattr(process_groups, '_watcher', None)
    monkeypatch.setattr(sys, 'executable', '/gone/python')

    assert DockerContainer('image').exec('grade').output == '1'
