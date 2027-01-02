"""Without its sandbox provider a command judges nothing. It says what is missing and what to do,
and exits 2: never 1, the code of a gym that failed."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from deepgym.core import DeepGym
from deepgym.exceptions import ProviderUnavailableError, SandboxUnreachableError
from deepgym.factory.scaffold import scaffold
from deepgym.harbor.grade_gym import GradeGym
from deepgym.models import Environment, RunResult
from deepgym.sandboxes.apple import AppleContainer
from deepgym.sandboxes.availability import UPDATE_E2B
from deepgym.sandboxes.cli import CliContainer
from deepgym.sandboxes.docker import DockerContainer
from tests.test_cli_mode import _COMMANDS, _FULL_MARKS, _deepgym
from tests.test_harbor_task_config import task_folder

_NO_DOCKER = (
    'Docker is not installed, or `docker` is not on your PATH. '
    'Get it from https://docs.docker.com/get-started/get-docker/'
)
_DOCKER_SILENT = 'Docker does not answer. Start it (`docker info` says what is wrong).'
_NOT_YOURS = (
    'Your user may not use Docker. '
    'https://docs.docker.com/engine/install/linux-postinstall/ says how to change that.'
)
_NO_CONTAINER = (
    "Apple's container is not installed, or `container` is not on your PATH. "
    'Get it from https://github.com/apple/container'
)
_CONTAINER_SILENT = "Apple's container does not answer. Start it with `container system start`."
_REFUSED = SandboxUnreachableError('E2B got no valid key (E2B_API_KEY): over')
_SOCKET = 'unix:///var/run/docker.sock'
# What `docker info` of versions 20.10, 28 and 29 says, and `container system status`.
_SAYS = {
    'docker 20.10, not running': (
        DockerContainer,
        f'ERROR: Cannot connect to the Docker daemon at {_SOCKET}. Is the docker daemon running?\n'
        'errors pretty printing info',
        _DOCKER_SILENT,
    ),
    'docker 29, not running': (
        DockerContainer,
        f'failed to connect to the docker API at {_SOCKET}; check if the path is correct and if '
        'the daemon is running: dial unix /var/run/docker.sock: connect: no such file or directory',
        _DOCKER_SILENT,
    ),
    'docker 20.10, not allowed': (
        DockerContainer,
        f'ERROR: Got permission denied while trying to connect to the Docker daemon socket at '
        f'{_SOCKET}: Get "http://%2Fvar%2Frun%2Fdocker.sock/v1.24/info": dial unix '
        '/var/run/docker.sock: connect: permission denied\nerrors pretty printing info',
        _NOT_YOURS,
    ),
    'docker 28, not allowed': (
        DockerContainer,
        f'ERROR: permission denied while trying to connect to the Docker daemon socket at {_SOCKET}'
        '\nerrors pretty printing info',
        _NOT_YOURS,
    ),
    'docker 29, not allowed': (
        DockerContainer,
        f'permission denied while trying to connect to the docker API at {_SOCKET}',
        _NOT_YOURS,
    ),
    'docker, a config file of another user': (
        DockerContainer,
        'WARNING: Error loading config file: /home/me/.docker/config.json: permission denied\n'
        f'Cannot connect to the Docker daemon at {_SOCKET}. Is the docker daemon running?',
        _DOCKER_SILENT,
    ),
    'container, not running': (
        AppleContainer,
        'apiserver is not running and not registered with launchd',
        _CONTAINER_SILENT,
    ),
}


def _stand_in(folder: Path, cli: type[CliContainer], says: str, status: int, to: int) -> None:
    """Put a program in the place of *cli* that answers what DeepGym asks it, on stream *to*."""
    asks = {'docker': 'info', 'container': 'system status'}[cli.cli]
    program = folder / cli.cli
    program.write_text(
        f'#!/bin/sh\n[ "$*" = "{asks}" ] || exit 64\n'
        f"cat >&{to} <<'END'\n{says}\nEND\nexit {status}\n"
    )
    program.chmod(0o755)


@pytest.mark.parametrize('to', [1, 2], ids=['stdout', 'stderr'])
@pytest.mark.parametrize(('cli', 'says', 'problem'), _SAYS.values(), ids=_SAYS)
def test_a_container_cli_that_does_not_work_is_told_by_its_reason(
    cli: type[CliContainer],
    says: str,
    problem: str,
    to: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('PATH', f'{tmp_path}:/usr/bin:/bin')
    _stand_in(tmp_path, cli, says, 1, to)
    assert cli.problem() == problem

    _stand_in(tmp_path, cli, says, 0, to)  # a warning of one that works, say
    assert cli.problem() == ''


@pytest.mark.parametrize(
    ('cli', 'missing', 'silent'),
    [
        (DockerContainer, _NO_DOCKER, _DOCKER_SILENT),
        (AppleContainer, _NO_CONTAINER, _CONTAINER_SILENT),
    ],
)
def test_so_is_one_that_is_not_there_or_gives_no_answer(
    cli: type[CliContainer],
    missing: str,
    silent: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('PATH', str(tmp_path))
    assert cli.problem() == missing

    _stand_in(tmp_path, cli, '', 0, 1)
    monkeypatch.setattr(subprocess, 'run', Mock(side_effect=subprocess.TimeoutExpired(cli.cli, 15)))
    assert cli.problem() == silent


@pytest.fixture
def _gym(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A gym and two answers in the working directory."""
    monkeypatch.chdir(tmp_path)
    scaffold('cents', 'function', tmp_path)
    for name in ('reverse_string', 'fizzbuzz'):
        Path(f'{name}.py').write_text(name)


@pytest.mark.usefixtures('_gym', 'keys')
@pytest.mark.parametrize('command', [*_COMMANDS, 'screen'])
def test_a_command_without_docker_says_so_and_exits_2(
    command: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setenv('PATH', str(tmp_path))
    screen = ['screen', './cents', '--model', 'fake-model', '--attempts', '2']

    assert _deepgym(monkeypatch, *_COMMANDS.get(command, screen), '--mode', 'docker') == 2

    out, err = capsys.readouterr()
    if command == 'run':  # it prints the result of a run without a verdict
        assert 'ERROR (sandbox_error)' in out and f'{_NO_DOCKER}\n' in out
    else:
        assert err == f'Error: {_NO_DOCKER}\n'
    assert not Path('screen.jsonl').exists()


@pytest.mark.usefixtures('_gym')
@pytest.mark.parametrize(
    ('mode', 'module', 'said'),
    [
        (
            'e2b',
            'e2b',
            "mode='e2b' needs its SDK: pip install 'deepgym[e2b]', or pip install "
            "'deepgym[e2b-desktop]' for desktops",
        ),
        (
            'modal',
            'deepgym.sandboxes.modal',
            "mode='modal' needs its SDK: pip install 'deepgym[modal]'",
        ),
        (
            'daytona',
            'daytona',
            "daytona is required. Install it with: pip install 'deepgym[daytona]'",
        ),
    ],
)
def test_so_does_one_without_the_providers_client(
    mode: str,
    module: str,
    said: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    for name in [name for name in sys.modules if name.startswith('deepgym.sandboxes.e2b')]:
        monkeypatch.delitem(sys.modules, name)  # or it isn't imported again
    monkeypatch.setitem(sys.modules, module, None)

    assert _deepgym(monkeypatch, 'qa', 'cents', '--mode', mode) == 2
    assert capsys.readouterr().err == f'Error: {said}\n'


@pytest.mark.parametrize(
    'broken',
    [
        ImportError("cannot import name 'Timestamp' from 'protobuf.wkt'", name='protobuf.wkt'),
        ModuleNotFoundError("No module named 'protobuf'", name='protobuf'),
        ImportError("cannot import name 'Template' from 'e2b'", name='e2b'),
    ],
    ids=['half deleted', 'deleted', 'too old'],
)
def test_an_installed_sdk_that_does_not_import_is_not_called_missing(
    monkeypatch: pytest.MonkeyPatch, broken: ImportError
) -> None:
    """pip leaves the E2B SDK so after some updates, and installing the extra changes nothing."""

    class _Broken:
        def find_spec(self, name: str, *_: object) -> None:
            if name == 'deepgym.sandboxes.e2b':
                raise broken

    monkeypatch.delitem(sys.modules, 'deepgym.sandboxes.e2b', raising=False)
    monkeypatch.setattr(sys, 'meta_path', [_Broken(), *sys.meta_path])
    with pytest.raises(ProviderUnavailableError) as raised:
        DeepGym(mode='e2b')
    said = str(raised.value)
    assert f'it is installed: {broken}. ' in said and said.endswith(f': {UPDATE_E2B}')


@pytest.mark.usefixtures('_gym')
def test_so_does_one_without_a_key_for_daytona(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """Its client can't be made then. E2B's and Modal's refuse the first sandbox."""
    pytest.importorskip('daytona')
    for name in ('DAYTONA_API_KEY', 'DAYTONA_JWT_TOKEN', 'DAYTONA_ORGANIZATION_ID'):
        monkeypatch.delenv(name, raising=False)

    assert _deepgym(monkeypatch, 'qa', 'cents', '--mode', 'daytona') == 2
    assert 'Set DAYTONA_API_KEY' in capsys.readouterr().err


@pytest.mark.usefixtures('_gym')
def test_so_does_one_without_a_key_for_its_model(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)

    assert _deepgym(monkeypatch, 'qa', 'cents', '--model', 'a-model', '--mode', 'e2b') == 2
    assert 'Error: --model needs OPENAI_API_KEY' in capsys.readouterr().err


def test_harbor_grade_exits_2_with_a_refused_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setattr('deepgym.core.check_provider', lambda name: None)
    monkeypatch.setattr(GradeGym, 'run_then_clean_up', Mock(side_effect=_REFUSED))
    task = str(task_folder(tmp_path / 'task', '[environment]\ndocker_image = "agent"\n'))
    (patch := tmp_path / 'fix.diff').write_text('')

    assert _deepgym(monkeypatch, 'harbor', 'grade', task, '--patch', str(patch)) == 2
    assert capsys.readouterr().err.endswith(f'Error: {_REFUSED}\n')


@pytest.mark.usefixtures('_gym')
@pytest.mark.parametrize('command', ['run-batch', 'eval'])
@pytest.mark.parametrize(('judged', 'code'), [(True, 0), (False, 2)])
def test_a_batch_exits_2_if_nothing_in_it_was_judged(
    command: str, judged: bool, code: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    def run(self: DeepGym, env: Environment, answer: str) -> RunResult:
        if judged and answer == 'fizzbuzz':
            return _FULL_MARKS.model_copy(update={'score': 0.0, 'passed': False})
        raise _REFUSED

    monkeypatch.setattr(DeepGym, 'run', run)

    assert _deepgym(monkeypatch, *_COMMANDS[command], '--mode', 'local') == code


@pytest.mark.usefixtures('_gym')
def test_eval_says_so_if_no_file_names_an_environment(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    for name in ('reverse_string', 'fizzbuzz'):
        Path(f'{name}.py').rename(f'{name[1:]}.py')

    assert _deepgym(monkeypatch, *_COMMANDS['eval'], '--mode', 'local') == 2
    said = 'Error: none of the files in . names an environment of coding\n'
    assert capsys.readouterr().err.endswith(said)
