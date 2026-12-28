"""A folder that holds Harbor tasks is no gym: each command names one, and says how to use all."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from deepgym.cli import main
from deepgym.registry import harbor_tasks_in
from tests.test_harbor_task_config import task_folder


def _said(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], *words: str
) -> tuple[int, str]:
    monkeypatch.setattr(sys, 'argv', ['deepgym', *words])
    with pytest.raises(SystemExit) as stopped:
        main()
    said = capsys.readouterr()
    return stopped.value.code, said.out + said.err


def _tasks(root: Path, *names: str) -> None:
    for name in names:
        task_folder(root / name, '')


BY_NAME = (
    ', or give them a name with deepgym harbor import tasks --register NAME, and use NAME, or '
    'NAME/cart for one'
)


@pytest.mark.parametrize(
    ('command', 'more'),
    [
        ('check tasks', BY_NAME),
        ('check tasks --mode local', BY_NAME),
        ('qa tasks --mode local', BY_NAME),
        ('run tasks --solution solve.sh --mode local', BY_NAME),
        ('harbor grade tasks --patch solve.sh', ''),
    ],
)
def test_a_folder_of_harbor_tasks_says_how_to_use_them(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: str,
    more: str,
) -> None:
    _tasks(tmp_path / 'tasks', 'shop', 'cart')
    (tmp_path / 'solve.sh').write_text('true\n')
    monkeypatch.setenv('HOME', str(tmp_path / 'home'))
    monkeypatch.chdir(tmp_path)

    code, said = _said(monkeypatch, capsys, *command.split())

    assert code == 2
    line = next(line for line in said.splitlines() if 'It holds' in line)
    assert line.endswith(f'It holds 2 Harbor tasks: name one, such as tasks/cart{more}')


def test_a_command_to_copy_works_for_a_name_with_a_blank(tmp_path: Path) -> None:
    folder = tmp_path / 'my tasks'
    _tasks(folder, 'cart')
    assert harbor_tasks_in(folder) == f". It holds a Harbor task: '{folder}/cart'"
    _tasks(folder, 'shop')
    assert f"deepgym harbor import '{folder}' --register NAME, " in harbor_tasks_in(folder)


def test_a_folder_with_a_part_of_a_gym_is_checked_as_one_that_is_not_finished(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / 'begun').mkdir()
    (tmp_path / 'begun/metadata.json').write_text('{"name": "begun"}')
    monkeypatch.chdir(tmp_path)

    code, said = _said(monkeypatch, capsys, 'check', 'begun', '--mode', 'local')

    assert code == 1 and 'task.md is missing or empty' in said and 'Harbor' not in said
