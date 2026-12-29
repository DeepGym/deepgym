"""E2B starts each command in a login shell. A sandbox reads the image's start files, such as
/etc/profile, once, as it starts, and none of its commands reads them again."""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from deepgym.exceptions import SandboxUnresponsiveError
from deepgym.sandboxes.protocol import TRUSTED_PATH, ExecResult
from tests.e2b_exec_support import Client, lost_in, open_e2b

GREETING = 'printf "Welcome = "; printf "No mail for " >&2; echo once >> "$HOME/reads"\n'

Start = Callable[..., tuple[object, Client]]


@pytest.fixture
def start(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Start]:
    """Starts a sandbox whose image has this start file, and this record of ENV, if any."""
    home, record = tmp_path / 'home', tmp_path / 'record'
    home.mkdir()
    for box, client in open_e2b(monkeypatch, tmp_path):
        from deepgym.sandboxes.e2b.image_env import READ, RECORD

        read = READ.replace(RECORD, str(record))
        monkeypatch.setattr(sys.modules[type(box).__module__], 'READ', read)

        def start(
            start_file: str, sets: str | None = None, template: str | None = None
        ) -> tuple[object, Client]:
            (home / '.bash_profile').write_text(start_file)
            if sets is not None:
                record.write_text(sets)
            return type(box)(template), client

        yield start


def test_they_are_read_once_and_nothing_that_they_print_shows(start: Start, tmp_path: Path) -> None:
    box, client = start(f'{GREETING}export SETTING="of a start file"')

    ran = box.exec('echo "$SETTING"; echo err >&2; exit 3')

    assert ran == ExecResult(3, 'of a start file\nerr\n')
    # A command that E2B loses has the daemon asked for its name, and another one would count
    # against the policy.
    box.policy_ran, box._works = True, lambda: True
    client.plan, client.forgets = ['drop:0'], True
    assert not isinstance(lost_in(box, 'sleep 0.2'), SandboxUnresponsiveError)
    assert (tmp_path / 'home/reads').read_text() == 'once\n'


@pytest.mark.parametrize('start_file', ['exit 5', 'exec true', 'tail -f /dev/null &'])
def test_none_keeps_a_sandbox_from_starting(start: Start, start_file: str) -> None:
    box, _ = start(start_file)
    assert box.exec('echo own') == ExecResult(0, 'own\n')


def test_roots_logout_file_is_not_read(start: Start, tmp_path: Path) -> None:
    (tmp_path / 'home/.bash_logout').write_text('echo Bye')
    box, _ = start('')
    assert box.exec('echo own; exit 3') == ExecResult(3, 'own\n')


def test_a_command_works_as_in_any_other_shell(start: Start) -> None:
    """What keeps E2B's own shell from the start files is not left for it."""
    box, _ = start(GREETING)
    variables = box.exec('/usr/bin/env').output
    assert 'POSIXLY_CORRECT' not in variables and 'Welcome' not in variables
    assert box.exec('/bin/bash -l -c true').output == 'Welcome = No mail for '


@pytest.mark.parametrize(
    ('at_login', 'image', 'found'),
    [
        ('{front}:{usual}', None, 'front'),
        ('{front}:{usual}', '{image}:{usual}', 'front'),
        ('{usual}:{behind}', '{image}:{usual}', 'image'),
        ('{usual}:{behind}', '{usual}', 'behind'),
    ],
)
def test_path_has_the_folders_of_both(
    start: Start, tmp_path: Path, at_login: str, image: str | None, found: str
) -> None:
    """A start file sets the usual folders anew, and its own in front of them or behind."""
    folders = {'usual': TRUSTED_PATH}
    for name in ('front', 'image', 'behind'):
        (tool := tmp_path / name / 'tool').parent.mkdir()
        tool.write_text(f'#!/bin/sh\necho {name}\n')
        tool.chmod(0o755)
        folders[name] = str(tool.parent)
    sets = image and f'PATH={image.format(**folders)}\0'
    box, _ = start(f'export PATH={at_login.format(**folders)}', sets)
    assert box.exec('tool').output == f'{found}\n'


def test_of_any_other_variable_env_wins(start: Start) -> None:
    """What it sets is named apart, for the tests."""
    box, _ = start('set -C; export WORDS="of a start file" OTHER=1', 'WORDS=of ENV\0')
    assert box.exec('echo "$WORDS, $OTHER"').output == 'of ENV, 1\n'
    assert box.set_by_env == {'WORDS': 'of ENV'}


def test_on_the_policys_own_machine_none_is_read(
    start: Start, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    box, _ = start('')
    monkeypatch.setattr(sys.modules[type(box).__module__], '_POLICY_SNAPSHOTS', {'saved'})
    box, _ = start(f'{GREETING}export SETTING=1', template='saved')
    assert box.exec('echo "${SETTING-unset}"').output == 'unset\n' and box.set_by_env == {}
    assert not (tmp_path / 'home/reads').exists()
