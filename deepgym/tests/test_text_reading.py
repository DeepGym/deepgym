"""A file of an environment folder that is not UTF-8 text is named, with the line to look at."""

from __future__ import annotations

from pathlib import Path

import pytest

from deepgym import DeepGym
from deepgym.factory.check import check_env, lint_env
from deepgym.factory.scaffold import scaffold
from deepgym.registry import load_environment_dir
from deepgym.text_reading import read_text
from tests.test_factory import _cli

_NOT_TEXT = 'first\nsecond, café\n'.encode('latin-1')


def test_a_text_file_is_read_as_it_is(tmp_path: Path) -> None:
    (path := tmp_path / 'task.md').write_bytes('café\r\n'.encode())
    assert (read_text(path), read_text(path, newline='')) == ('café\n', 'café\r\n')


@pytest.mark.parametrize(
    ('kind', 'name', 'check'),
    [
        ('function', 'verifier.py', 'verifier_source'),
        ('function', 'task.md', 'files'),
        ('function', 'reference_solution.py', 'files'),
        ('multi-turn', 'verifier.py', 'verifier_source'),
        ('multi-turn', 'task.md', 'files'),
    ],
)
def test_one_that_is_not_utf8_is_named(tmp_path: Path, kind: str, name: str, check: str) -> None:
    gym = scaffold('mine', kind, tmp_path)
    (gym / name).write_bytes(_NOT_TEXT)
    says = f'mine/{name} is not UTF-8 text: save it as UTF-8, and look at line 2'

    failed = [row for row in check_env(gym, DeepGym(mode='local')) if row.status == 'fail']
    assert [(row.name, row.details) for row in failed] == [(check, says)]
    lint_env(gym)  # it has nothing to add, and does not end the command
    with pytest.raises(ValueError, match=f'^{says}$'):
        load_environment_dir(gym)


@pytest.mark.parametrize('name', ['verifier.py', 'reference_solution.py'])
def test_one_such_gym_does_not_cost_the_others_their_reports(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'reports'))
    for gym in ('bad', 'good'):
        scaffold(gym, 'function', tmp_path)
    (tmp_path / 'bad' / name).write_bytes(_NOT_TEXT)

    assert _cli('qa', str(tmp_path / 'bad'), str(tmp_path / 'good'), '--reruns', '0') == 1

    out = capsys.readouterr().out
    assert f'bad: load: bad/{name} is not UTF-8 text: ' in out
    assert 'Environments: 1 passed, 1 failed, ' in out


def test_an_answer_that_is_not_utf8_is_named_too(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    gym = scaffold('mine', 'function', tmp_path)
    (tmp_path / 'wrong.py').write_bytes(_NOT_TEXT)

    assert _cli('run', str(gym), '--solution', str(tmp_path / 'wrong.py'), '--mode', 'local') == 2

    said = (
        f'Error: {tmp_path.name}/wrong.py is not UTF-8 text: save it as UTF-8, and look at line 2'
    )
    assert said in capsys.readouterr().err
