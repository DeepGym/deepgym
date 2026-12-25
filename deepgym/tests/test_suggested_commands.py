"""A command DeepGym prints for a gym's folder is one it takes, next to a registered gym of that
name too."""

import re
import shlex
from pathlib import Path

import pytest

from deepgym.cli import _env_target
from deepgym.factory.approval import folder_argument
from tests.test_factory import _cli


def test_what_new_and_check_suggest_is_taken_next_to_a_registered_gym_of_that_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)

    assert _cli('new', 'reverse_string', '--kind', 'function') == 0
    assert _cli('check', './reverse_string') == 0

    printed = capsys.readouterr().out
    commands = [shlex.split(line) for line in re.findall(r'deepgym ((?:check|qa) .*)', printed)]
    assert [command[0] for command in commands] == ['check', 'qa', 'qa']
    for _, folder, *_ in commands:
        assert _env_target(folder) == Path('reverse_string')


@pytest.mark.parametrize(
    ('folder', 'argument'),
    [
        ('gym', './gym'),
        ('gyms/gym', './gyms/gym'),
        ('.gym', './.gym'),
        ('my gym', "'./my gym'"),
        ('../gym', '../gym'),
        ('.', '.'),
        ('/gyms/gym', '/gyms/gym'),
    ],
)
def test_a_folder_is_written_so_that_no_command_takes_it_for_a_name(
    folder: str, argument: str
) -> None:
    assert folder_argument(Path(folder)) == argument
    assert Path(*shlex.split(argument)) == Path(folder)
