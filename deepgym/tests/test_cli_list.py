"""`deepgym list` prints the registered names; the starter examples only with --examples."""

import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from deepgym.cli import main
from deepgym.registry import entry_label, is_example, list_environments, register_benchmark


def test_list_prints_every_registered_name_but_the_starter_examples(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with patch.object(sys, 'argv', ['deepgym', 'list']):
        main()

    printed = capsys.readouterr().out.splitlines()
    assert printed == [entry_label(entry) for entry in list_environments() if not is_example(entry)]
    assert 'oss_python_fixes/split_after' in printed
    assert 'coin_change' not in printed


def test_list_examples_prints_every_registered_name(capsys: pytest.CaptureFixture[str]) -> None:
    with patch.object(sys, 'argv', ['deepgym', 'list', '--examples']):
        main()

    printed = capsys.readouterr().out.splitlines()
    assert printed == [entry_label(entry) for entry in list_environments()]
    assert 'coin_change' in printed


def test_list_prints_a_gym_you_registered(
    registry_cache: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mine = tmp_path / 'my_gym'
    mine.mkdir()
    register_benchmark('local', [mine], {})
    with patch.object(sys, 'argv', ['deepgym', 'list']):
        main()

    assert 'local/my_gym' in capsys.readouterr().out.splitlines()
