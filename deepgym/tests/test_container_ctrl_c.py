"""The Ctrl-C of a terminal goes to every program of a command, also to Docker's CLI."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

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
    """It hears a terminal's Ctrl-C until it has a session of its own."""
    ends = {'run': [0], 'exec': [-signal.SIGINT, 0], 'rm': [-signal.SIGINT, 0]}

    def run(argv: list[str], **_: object) -> subprocess.CompletedProcess:
        return subprocess.CompletedProcess(argv, ends[argv[1]].pop(0), b'graded', b'')

    monkeypatch.setattr(subprocess, 'run', run)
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
    box = DockerContainer('image')

    assert box.delete() and not caplog.records


def test_it_ends_what_may_pull_an_image(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    alone = {}

    def run(argv: list[str], **options: object) -> subprocess.CompletedProcess:
        alone[argv[1]] = options['start_new_session']
        return subprocess.CompletedProcess(argv, argv[1] == 'image', b'', b'')

    monkeypatch.setattr(subprocess, 'run', run)
    DockerContainer.build(tmp_path)
    DockerContainer('image').delete()

    assert alone == {'image': True, 'build': False, 'run': False, 'rm': True}
