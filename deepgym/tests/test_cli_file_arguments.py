"""A flag that takes a file or the text itself: the name of a file that is not there is an error,
and nothing is graded on it."""

import sys
from pathlib import Path

import pytest

from deepgym import DeepGym
from deepgym.cli import _read_file_or_string, main
from deepgym.factory.scaffold import scaffold

_LONG = 'x = [' + ', '.join(map(str, range(200))) + ']'


def _never(*args: object, **kwargs: object) -> None:
    raise AssertionError('an answer was graded')


@pytest.mark.parametrize(
    'command',
    [
        'run ./gym --solution {}',
        'run ./gym --solution {} --json',
        'run --task {} --verifier V --solution S',
        'run --task T --verifier {} --solution S',
        'run-batch --task T --verifier {} --solutions-dir ./gym',
        'create --name N --task {} --verifier V',
        'audit --task T --verifier {}',
    ],
)
def test_a_file_that_is_not_there_ends_the_command(
    command: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.chdir(tmp_path)
    scaffold('gym', 'function', tmp_path)
    for name in ('run', 'run_batch'):
        monkeypatch.setattr(DeepGym, name, _never)
    monkeypatch.setattr(sys, 'argv', ['deepgym', *command.format('nofile.py').split()])

    with pytest.raises(SystemExit) as ended:
        main()
    out, err = capsys.readouterr()
    assert (ended.value.code, out) == (2, '')
    assert err.startswith('Error: there is no file nofile.py. ')


@pytest.mark.parametrize(
    'name',
    'wrong.py fix.diff fix.patch answer.json answer.txt task.md answer.jq no/such/folder/wrong.py'
    ' ./wrong ../wrong answers/wrong'.split()
    + ['answers/my answer.py', '/tmp/no-such-answer'],
)
def test_this_names_a_file(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    (tmp_path / 'answers').mkdir()
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as ended:
        _read_file_or_string(name)
    assert ended.value.code == 2 and f'there is no file {name}' in capsys.readouterr().err


@pytest.mark.parametrize(
    'text',
    [
        'def half(x): return x/2',
        'print(10/2)',
        '1/2',
        'N/A',
        '',
        'Fix the bug in parser.py',
        'Return a/b, or 0.',
        'answers/old.py fails since yesterday. Repair it.',
        'answers/ is out of date',
        '/help',
        'import answers\n# from answers/old.py',
        './configure\nmake',
        _LONG,
    ],
)
def test_this_is_the_text_itself(
    text: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / 'answers').mkdir()
    monkeypatch.chdir(tmp_path)
    assert _read_file_or_string(text) == text
