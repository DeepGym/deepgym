"""What a sandbox session's commands print and get."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from deepgym.sandboxes import TRUSTED_PATH
from deepgym.session import SandboxBackend
from tests.local_box import DAYTONA, E2B, IMAGE, LocalBox, local_box_backend

CALLS: dict[str, Callable[[SandboxBackend], object]] = {
    "the agent's": lambda b: b.exec('echo said', 30).output,
    "the agent's long one": lambda b: b.exec(f'echo said; : {"x" * 40_000}', 30).output,
    "a tool's": lambda b: b.exec_input('cat', 'said\n', 30).output,
    "the task's": lambda b: b.exec_root('echo said', 30, offline=True, env={}).output,
    'our own': lambda b: b.exec_trusted('echo said', 30).output,
    "the verifier's": lambda b: b.verify('print("said")', 30).stdout,
}

no_zsh = pytest.mark.skipif(not Path(DAYTONA[0]).exists(), reason='needs zsh')


@pytest.fixture(params=[E2B, pytest.param(DAYTONA, marks=no_zsh)], ids=['e2b', 'daytona'])
def opened(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[SandboxBackend, LocalBox]:
    return local_box_backend(tmp_path, monkeypatch, request.param)


@pytest.mark.parametrize('call', CALLS)
def test_a_command_prints_only_its_own_words(
    opened: tuple[SandboxBackend, LocalBox], tmp_path: Path, call: str
) -> None:
    backend, box = opened
    for name in ('.bash_profile', '.bash_logout', '.bashrc', '.zshenv'):
        (tmp_path / 'home' / name).write_text(f'echo not {name}\n')

    assert CALLS[call](backend) == 'said\n'

    assert not [text for text in box.printed if 'not ' in text]


@pytest.mark.parametrize('call', CALLS)
def test_a_command_starts_clean(opened: tuple[SandboxBackend, LocalBox], call: str) -> None:
    backend, box = opened

    CALLS[call](backend)
    backend.exec('true', 30, {'SETTING': 'x'})

    assert box.envs == [dict.fromkeys(IMAGE, '')] * len(box.envs) != []


def test_the_agents_command_gets_its_variables(
    opened: tuple[SandboxBackend, LocalBox], tmp_path: Path
) -> None:
    backend, _ = opened
    said = 'echo "$HOME,$PATH,$LANG,$BASH_ENV,$SETTING"; pwd'

    output = backend.exec(said, 30, {'LANG': 'POSIX', 'SETTING': "it's $HOME"}).output

    home, work = tmp_path / 'home', (tmp_path / 'work').resolve()
    assert output == f"{home},{IMAGE['PATH']},POSIX,,it's $HOME\n{work}\n"


def test_our_own_commands_get_our_path(opened: tuple[SandboxBackend, LocalBox]) -> None:
    backend, _ = opened

    assert backend.exec_trusted('echo "$PATH"', 30).output == f'{TRUSTED_PATH}\n'
