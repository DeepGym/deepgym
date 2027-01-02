"""The command that keeps a Docker container running. It also has to collect the ended processes
that lost their parent: they count among the 512 that a container may have."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import pytest

from deepgym import DeepGym
from deepgym.exceptions import SandboxError
from deepgym.models import Action, MultiTurnEnvironment
from deepgym.sandboxes.docker import DockerContainer
from deepgym.sandboxes.docker.sandbox import _COLLECTS
from tests.live_providers import needs_live

_LIVE = pytest.mark.parametrize(
    'image', [pytest.param('python:3.12-slim', marks=needs_live('docker'))]
)
_AS_IS = ('sleep', 'infinity')
# Ends the `sleep` that the shell waits for. Until the shell has started it, there is none.
_END_ITS_SLEEP = """
for p in /proc/[0-9]*; do
    [ $p != /proc/1 ] && grep -qsx sleep $p/comm && kill -9 ${p#/proc/} && echo ended
done
"""
_ORPHANS = """
import os, sys
for _ in range(600):
    child = os.fork()
    if child == 0:
        os.fork()
        os._exit(0)
    os.waitpid(child, 0)
print('left 600')
"""
_RIGHT_IF_42 = """
import json
right = open('answer.txt').read() == '42\\n'
print(json.dumps({'score': float(right), 'passed': right}))
"""


def _sleep_instead(folder: Path, script: str) -> dict[str, str]:
    """Put a `sleep` into *folder* that is *script*; return the variables that make it the first."""
    sleep = folder / 'sleep'
    sleep.write_text(f'#!/bin/sh\n{script}\n')
    sleep.chmod(0o755)
    return {'PATH': f'{folder}:/usr/bin:/bin'}


class _Docker:
    """Docker with one image. Each look at its ENTRYPOINT gets the next of *looks*, None while the
    image is not pulled yet. A pull ends with exit code *pulls*, or takes too long if that is None.
    """

    def __init__(self, looks: Sequence[str | None], pulls: int | None = 0) -> None:
        self._looks, self._pulls = iter(looks), pulls
        self.asked: list[str] = []
        self.waits: list[str] = []

    def run(self, argv: list[str], **options: object) -> subprocess.CompletedProcess:
        self.asked.append(argv[1])
        code, said = 0, ''
        if argv[1] == 'image' and (said := next(self._looks)) is None:
            code, said = 1, ''
        elif argv[1] == 'pull':
            if self._pulls is None:
                raise subprocess.TimeoutExpired(argv, 300)
            code = self._pulls
        elif argv[1] == 'run':
            self.waits = argv[argv.index('img') + 1 :]
        return subprocess.CompletedProcess(argv, code, said.encode(), b'')


@pytest.mark.parametrize(
    ('looks', 'pulls', 'waits'),
    [
        (['null'], 0, _COLLECTS),
        (['[]'], 0, _COLLECTS),
        (['["tail", "-f", "/dev/null"]'], 0, _AS_IS),
        (['<no value>'], 0, _AS_IS),
        ([None, 'null'], 0, _COLLECTS),
        ([None, '["tini"]'], 0, _AS_IS),
        ([None, None], 1, _AS_IS),
    ],
    ids=['none', 'empty', 'own', 'unread', 'pulled, none', 'pulled, own', 'not pulled'],
)
def test_an_image_with_an_entrypoint_gets_sleep_as_its_arguments(
    monkeypatch: pytest.MonkeyPatch, looks: list[str | None], pulls: int, waits: tuple[str, ...]
) -> None:
    docker = _Docker(looks, pulls)
    monkeypatch.setattr(subprocess, 'run', docker.run)

    DockerContainer('img')

    assert docker.waits == list(waits)
    assert docker.asked == (
        ['image', 'pull', 'image', 'run'] if None in looks else ['image', 'run']
    )


@pytest.mark.parametrize('pulls', [130, None], ids=['stopped', 'too slow'])
def test_nothing_starts_after_a_pull_that_was_ended(
    monkeypatch: pytest.MonkeyPatch, pulls: int | None
) -> None:
    docker = _Docker([None], pulls)
    monkeypatch.setattr(subprocess, 'run', docker.run)

    with pytest.raises(SandboxError, match='start'):
        DockerContainer('img')

    assert docker.asked == ['image', 'pull']


def test_it_waits_on_if_a_program_ends_its_sleep(tmp_path: Path) -> None:
    env = _sleep_instead(tmp_path, 'echo "$*" >> slept; exit 137')

    subprocess.run(_COLLECTS, env=env, cwd=tmp_path, timeout=10)

    assert (tmp_path / 'slept').read_text() == 'infinity\ninfinity\n'


@pytest.mark.skipif(sys.platform != 'linux', reason='Linux process adoption')
def test_it_collects_an_ended_process_that_lost_its_parent(tmp_path: Path) -> None:
    """Without Docker: the call gives it such processes, as a container gives them to process 1."""
    env = _sleep_instead(tmp_path, '(/bin/true & echo $! > orphan)\nexec /bin/sleep 20')
    adopts = 'import ctypes, os, sys; ctypes.CDLL(None).prctl(36, 1); '
    starts = 'os.execvp(sys.argv[1], sys.argv[1:])'
    main = subprocess.Popen(
        [sys.executable, '-c', adopts + starts, *_COLLECTS],
        env=env, cwd=tmp_path, start_new_session=True,
    )  # fmt: skip
    try:
        orphan, until = tmp_path / 'orphan', time.monotonic() + 10
        while not (orphan.exists() and orphan.read_text()) and time.monotonic() < until:
            time.sleep(0.02)
        ended = Path('/proc', orphan.read_text().strip())
        while ended.exists() and time.monotonic() < until:
            time.sleep(0.02)
        assert not ended.exists() and main.poll() is None
    finally:
        os.killpg(main.pid, signal.SIGKILL)
        main.wait()


@_LIVE
def test_ended_processes_take_no_place(image: str) -> None:
    env = MultiTurnEnvironment(
        task='t',
        image=image,
        files={'orphans.py': _ORPHANS},
        final_verifier_code=_RIGHT_IF_42,
    )
    with DeepGym(mode='docker').session(env) as session:
        session.start()
        for command, said in (
            ('echo 42 > answer.txt', ''),
            ('python3 orphans.py', 'left 600'),
            ('echo on', 'on'),
        ):
            step = session.step(Action(action_type='bash', content=command))
            assert step.observation.content.strip() == said
        assert session.score().score == 1.0


def _in_time(box: DockerContainer, command: str, says: str) -> str:
    """What *command* says in *box*, asked until that is *says* or 30 seconds are over."""
    until = time.monotonic() + 30
    while (said := box.exec(command).output) != says and time.monotonic() < until:
        time.sleep(0.05)
    return said


@_LIVE
def test_it_outlives_the_end_of_its_sleep(image: str) -> None:
    box = DockerContainer(image=image)
    try:
        assert _in_time(box, _END_ITS_SLEEP, 'ended\n') == 'ended\n'
        assert _in_time(box, 'cat /proc/1/comm', 'sleep\n') == 'sleep\n'
    finally:
        box.delete()


@pytest.mark.parametrize('main', [pytest.param('tail', marks=needs_live('docker'))])
def test_an_entrypoint_that_reads_its_arguments_starts(tmp_path: Path, main: str) -> None:
    dockerfile = f'FROM python:3.12-slim\nENTRYPOINT ["{main}", "-f", "/dev/null"]\n'
    (tmp_path / 'Dockerfile').write_text(dockerfile)
    box = DockerContainer(image=DockerContainer.build(tmp_path))
    try:
        assert box.exec('sleep 1; cat /proc/1/comm').output == f'{main}\n'
    finally:
        box.delete()
