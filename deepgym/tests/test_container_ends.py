"""A container ends with its main program, which is the image's ENTRYPOINT if it has one. That kills
what runs in it, and Docker still lists the container until it has cleared it up."""

from __future__ import annotations

import json
import math
import subprocess
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from deepgym.exceptions import SandboxDiedError, SandboxError, SandboxUnreachableError
from deepgym.sandboxes import ExecResult
from deepgym.sandboxes.docker import DockerContainer, sandbox
from deepgym.session import SandboxBackend
from tests.live_providers import needs_live
from tests.test_sandboxes import _SEALED_NEEDLE, _USERS, FakeSandbox

_LIVE = needs_live('docker')


class _Docker:
    """Docker with one container. A command in it ends with exit *code* and *says* that much. After
    *notices* seconds Docker knows that the container ended too, and clears it up for *clears*."""

    def __init__(
        self,
        code: int,
        says: str,
        notices: float,
        clears: float = 0,
        entrypoint: str | None = 'null',
    ) -> None:
        self._code, self.says, self._notices, self._clears = code, says, notices, clears
        self._entrypoint = entrypoint
        self._name = ''
        self.now, self._noticed = 0.0, math.inf

    def sleep(self, seconds: float) -> None:
        self.now += seconds

    def ends(self) -> None:
        """The container's main program ends."""
        self._noticed = self.now + self._notices

    def run(self, argv: list[str], **options: object) -> subprocess.CompletedProcess:
        code, said, cleared = 0, '', self._noticed + self._clears
        if argv[1] == 'run':
            self._name = argv[argv.index('--name') + 1]
        elif argv[1] == 'exec':
            code, said = self._code, self.says
            self.ends()
        elif argv[1] == 'ps' and self.now < cleared:
            row = {'Names': self._name, 'Image': 'img', 'State': 'running', 'CreatedAt': ''}
            said = json.dumps(row)
        elif argv[1:3] == ['container', 'inspect'] and self.now < self._noticed:
            said = 'true'
        elif argv[1:3] == ['container', 'inspect']:  # The answer waits until it is cleared up.
            if cleared == math.inf:
                self.now += 30
                raise subprocess.TimeoutExpired(argv, 30)
            self.now = max(self.now, cleared)
            code, said = (0, 'false') if self._clears else (1, '')
        elif argv[3:] == ['--format', '{{json .Config.Entrypoint}}', 'img']:
            if self._entrypoint is None:
                raise subprocess.TimeoutExpired(argv, 30)
            code, said = int(not self._entrypoint), self._entrypoint
        return subprocess.CompletedProcess(argv, code, said.encode(), b'')


@pytest.fixture
def docker(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> _Docker:
    docker = _Docker(*request.param)
    monkeypatch.setattr(subprocess, 'run', docker.run)
    clock = SimpleNamespace(
        monotonic=lambda: docker.now, sleep=docker.sleep, time_ns=lambda: round(docker.now * 1e9)
    )
    monkeypatch.setattr(sandbox, 'time', clock)
    return docker


@pytest.mark.parametrize('job', ['command', 'upload'])
@pytest.mark.parametrize(
    ('docker', 'waited'),
    [
        ((137, '', 0.2), 0.2),
        ((137, '', 0.2, 9), 9.2),
        ((127, 'OCI runtime exec failed: ...\r\n', 0, 0.2), 0.2),
        ((1, 'No such container\n', 0), 0),
    ],
    ids=['killed', 'much to clear up', 'never started', 'gone already'],
    indirect=['docker'],
)
def test_what_ended_with_its_container_says_so(docker: _Docker, job: str, waited: float) -> None:
    box = DockerContainer(image='img')

    with pytest.raises(SandboxDiedError) as died:
        box.upload(b'x', '/opt/x') if job == 'upload' else box.exec('chown -R agent /app')

    assert str(died.value) == f'Container {box.id} stopped: {docker.says.strip()}'
    assert docker.now == pytest.approx(waited, abs=0.06)


@pytest.mark.parametrize(
    ('docker', 'code', 'waited'),
    [
        ((137, '', math.inf), 137, 0.5),
        ((137, '', 0.2, math.inf), 137, 30.2),
        ((137, '{"score": 1}\n', 0.2), 137, 0),
        ((127, 'not found\n', math.inf), 127, 0),
    ],
    ids=['killed', 'Docker hangs', 'killed after its verdict', 'failed'],
    indirect=['docker'],
)
def test_a_command_keeps_its_result_unless_its_container_cut_it_off(
    docker: _Docker, code: int, waited: float
) -> None:
    result = DockerContainer(image='img').exec('kill -9 $$', timeout=60)

    assert result.exit_code == code
    assert docker.now == pytest.approx(waited, abs=0.06)


@pytest.mark.parametrize(
    ('docker', 'named'),
    [
        ((1, 'said', 0, 0, '["/bin/sh", "/my start.sh"]'), "/bin/sh '/my start.sh'"),
        ((1, 'said', 0, 0, 'null'), ''),
        ((1, 'said', 0, 0, ''), ''),
        ((1, 'said', 0, 0, None), ''),
        ((1, 'said', 0, 0, '5'), ''),
    ],
    ids=['one', 'none', 'not known', 'no answer', 'an odd answer'],
    indirect=['docker'],
)
def test_the_images_own_main_program_is_named(docker: _Docker, named: str) -> None:
    """On the first line: many places show no other."""
    box = DockerContainer(image='img')

    with pytest.raises(SandboxDiedError) as died:
        box.exec('true')

    first = (
        f"stopped. Its main program was the image's ENTRYPOINT, {named}, started with "
        if named
        else 'stopped: said'
    )
    assert str(died.value).startswith(f'Container {box.id} {first}')
    assert str(died.value).endswith('turns it off.\nsaid' if named else first)


@pytest.mark.parametrize(
    ('docker', 'ended'),
    [
        (
            (0, '', 0, 0, '["/start.sh"]'),
            "anything. Its main program was the image's ENTRYPOINT, /s",
        ),
        ((0, '', 0, 9), 'Container .* stopped before the agent did anything[.]$'),
        ((0, '', 0, math.inf), ''),
    ],
    ids=['its main program is named', 'much to clear up', 'Docker hangs'],
    indirect=['docker'],
)
def test_a_look_before_the_agents_first_action(docker: _Docker, ended: str) -> None:
    """Docker's listing still has the container while it clears it up."""
    box = DockerContainer(image='img')
    box.check_runs()
    assert docker.now == 0

    docker.ends()

    with pytest.raises(SandboxUnreachableError, match=ended) if ended else nullcontext():
        box.check_runs()


@pytest.mark.parametrize(
    'answer',
    [
        'WARNING: no JSON\n',
        '{"Names": "x"}\n',
        subprocess.TimeoutExpired('docker', 30),
        OSError(24, 'Too many open files'),
    ],
    ids=['no JSON', 'other JSON', 'none', 'no start'],
)
@pytest.mark.parametrize('docker', [(0, '', 0)], indirect=True)
def test_a_look_that_shows_nothing_lets_the_action_go_on(
    docker: _Docker, answer: str | Exception, monkeypatch: pytest.MonkeyPatch
) -> None:
    def run(argv: list[str], **options: object) -> subprocess.CompletedProcess:
        if isinstance(answer, Exception):
            raise answer
        return subprocess.CompletedProcess(argv, 0, answer.encode(), b'')

    box = DockerContainer(image='img')
    monkeypatch.setattr(subprocess, 'run', run)

    box.check_runs()


class _Kills(FakeSandbox):
    """A container that kills the setup's *step* once that has said something, and *ends* with
    it or not."""

    def __init__(self, step: str, ends: bool) -> None:
        super().__init__(True, [_USERS])
        self._step, self._ends, self._ended = step, ends, False

    def exec(self, command: str, **kwargs: object) -> ExecResult:
        if self._ended:
            raise SandboxDiedError('Container X stopped.')
        if self._step not in command:
            return super().exec(command, **kwargs)
        self._ended = self._ends
        return ExecResult(137, 'said')


@pytest.mark.parametrize(
    ('ends', 'error'), [(True, SandboxDiedError), (False, SandboxError)], ids=['ends', 'runs on']
)
@pytest.mark.parametrize('step', [_USERS[0], _SEALED_NEEDLE], ids=['first', 'last'])
def test_a_step_of_the_setup_that_its_container_cut_off(
    step: str, ends: bool, error: type[SandboxError]
) -> None:
    """What the step had said does not hide it, as no step of the setup is killed otherwise."""
    with pytest.raises(SandboxError) as failed:
        SandboxBackend(_Kills(step, ends))

    assert type(failed.value) is error


@pytest.mark.xdist_group('live-containers')
@pytest.mark.parametrize(
    'off', [pytest.param(False, marks=_LIVE), pytest.param(True, marks=_LIVE)], ids=['on', 'off']
)
def test_a_line_turns_it_off(tmp_path: Path, off: bool) -> None:
    lines = ['FROM python:3.12-slim', 'ENTRYPOINT ["sh", "-c", "sleep 1"]', 'ENTRYPOINT []']
    (tmp_path / 'Dockerfile').write_text('\n'.join(lines if off else lines[:2]))
    box = DockerContainer(image=DockerContainer.build(tmp_path))
    try:
        if off:
            assert box.exec('sleep 2; echo on') == ExecResult(0, 'on\n')
            return
        with pytest.raises(SandboxDiedError, match="ENTRYPOINT, sh -c 'sleep 1', started with"):
            box.exec('sleep 9')
    finally:
        box.delete()
