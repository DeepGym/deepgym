"""``deepgym screen`` replaces no file, and says how to give it another."""

from __future__ import annotations

from pathlib import Path

import pytest

from deepgym import cli_screen
from deepgym.cli import _build_parser

pytestmark = pytest.mark.usefixtures('keys')


@pytest.mark.parametrize(('option', 'name'), [('--out', 'screen.jsonl'), ('--keep', 'keep.txt')])
def test_a_file_that_is_there_stays_and_the_option_for_another_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, option: str, name: str
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr('deepgym.DeepGym', None)  # Nothing may start.
    Path(name).write_text('of an earlier screen')
    command = ['screen', 'fizzbuzz', '--model', 'm', '--mode', 'local', '--allow-local-exec']
    args = _build_parser().parse_args([*command, '--keep', 'keep.txt'])

    said = f'^Output already exists: {name}. Name another file with {option}$'
    with pytest.raises(FileExistsError, match=said):
        cli_screen.run(args)

    assert Path(name).read_text() == 'of an earlier screen'
