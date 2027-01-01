"""A restart of Docker stops its containers. That is no doing of the answer at work in one, so that
has no verdict. Docker doesn't say when it was started, but each start makes its default network
anew."""

from __future__ import annotations

import json
import subprocess
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from deepgym.exceptions import SandboxDiedError, SandboxUnreachableError
from deepgym.sandboxes.docker import DockerContainer
from deepgym.sandboxes.uploads import upload_all
from tests.live_providers import needs_live

_LIVE = needs_live('docker')
_LOOK_S = 5
_HANGS = subprocess.TimeoutExpired('docker', _LOOK_S)
_FILES = [(b'x', '/opt/x'), (b'y', '/opt/y')]


def _docker(look: str, made: int) -> str:
    return str(made) if '{{.Created.UnixNano}}' in look else ''


def _podman(look: str, made: int) -> str:
    """Its service makes its default network anew at each start, while containers live on."""
    return '' if 'com.docker.network.bridge.default_bridge' in look else _docker(look, made)


def _raises(failed: Exception) -> Callable[[str, int], str]:
    def says(look: str, made: int) -> str:
        raise failed

    return says


class _Docker:
    """Docker with a container that is gone once a command in it has ended, unless it *lives* on.
    Docker *restarts* during that command or not, and *says* when its default network was made."""

    def __init__(self) -> None:
        self.lives, self.restarts = False, False
        self.starting: Callable[[], object] = lambda: None
        self.fails: Exception | None = None
        self.says: Callable[[str, int], str] = _docker
        self.looks: list[float] = []
        self.start()

    def start(self) -> None:
        self._made = time.time_ns()

    def run(
        self, argv: list[str], *, timeout: float, **options: object
    ) -> subprocess.CompletedProcess:
        code, said = 0, ''
        if argv[1] == 'run':
            self._name = argv[argv.index('--name') + 1]
            self.starting()
        elif argv[1] == 'exec':
            code = 1
            if self.restarts:
                self.start()
            if self.fails:
                raise self.fails
        elif argv[1] == 'ps' and self.lives:
            row = {'Names': self._name, 'Image': 'img', 'State': 'running', 'CreatedAt': ''}
            said = json.dumps(row)
        elif argv[1:3] == ['network', 'inspect'] and argv[-1] == 'bridge':
            self.looks.append(timeout)
            said = self.says(argv[argv.index('--format') + 1], self._made)
        return subprocess.CompletedProcess(argv, code, f'{said}\n'.encode(), b'')


@pytest.fixture
def docker(monkeypatch: pytest.MonkeyPatch) -> _Docker:
    docker = _Docker()
    monkeypatch.setattr(subprocess, 'run', docker.run)
    return docker


@pytest.mark.parametrize('ahead_s', [0, 5], ids=['one clock', 'its clock is ahead'])
@pytest.mark.parametrize('job', ['command', 'upload', 'uploads'])
@pytest.mark.parametrize('fails', [None, _HANGS], ids=['ends', 'hangs'])
def test_what_a_restart_cut_off_has_no_verdict(
    docker: _Docker, fails: Exception | None, job: str, ahead_s: int
) -> None:
    box = DockerContainer(image='img')
    docker.restarts, docker.fails = True, fails
    docker.says = lambda look, made: _docker(look, made + ahead_s * 10**9)

    with pytest.raises(SandboxUnreachableError) as stopped:
        if job == 'command':
            box.exec('python3 answer.py')
        elif job == 'upload':
            box.upload(b'x', '/opt/x')
        else:
            upload_all(_FILES, box.upload, box.upload_together)

    assert str(stopped.value) == f'Docker was restarted, which stopped container {box.id}.'


@pytest.mark.parametrize(
    ('restarts', 'says'),
    [
        (False, _docker),
        (True, _podman),
        (True, lambda look, made: ''),
        (True, lambda look, made: _docker(look, made + 3600 * 10**9)),
        (True, _raises(_HANGS)),
        (True, _raises(OSError(24, 'Too many open files'))),
    ],
    ids=['no restart', 'Podman', 'no such network', 'a clock set back', 'it hangs', 'no start'],
)
def test_in_doubt_the_end_of_the_container_is_the_answers(
    docker: _Docker, restarts: bool, says: Callable[[str, int], str]
) -> None:
    box = DockerContainer(image='img')
    docker.restarts, docker.says = restarts, says

    with pytest.raises(SandboxDiedError, match=f'^Container {box.id} stopped'):
        box.exec('python3 answer.py')

    assert docker.looks == [_LOOK_S]


def test_starts_that_bring_docker_up_are_no_restart(docker: _Docker) -> None:
    """Docker is down, and 32 starts at once bring it up. What ends its own container then is still
    the answer, so the time to compare with is the one after the start."""
    docker.starting = Barrier(32, action=docker.start, timeout=60).wait
    with ThreadPoolExecutor(32) as pool:
        boxes = list(pool.map(lambda _: DockerContainer(image='img'), range(32)))

    for box in boxes:
        with pytest.raises(SandboxDiedError):
            box.exec('python3 answer.py')


def test_as_long_as_a_container_runs_nobody_looks(docker: _Docker) -> None:
    docker.lives = True

    assert DockerContainer(image='img').exec('false').exit_code == 1
    assert not docker.looks


@pytest.mark.parametrize(
    'restarted', [pytest.param(False, marks=_LIVE), pytest.param(True, marks=_LIVE)]
)
def test_docker_says_when_it_made_its_network(restarted: bool) -> None:
    box = DockerContainer()
    try:
        if restarted:
            box._started = 0  # as if Docker had been started after it
        assert box._restarted() is restarted
    finally:
        box.delete()
