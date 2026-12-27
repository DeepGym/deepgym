"""``deepgym freeze`` lists the files of a folder, and ``--check`` names what is not as it was."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import unicodedata
from pathlib import Path

import pytest

from deepgym.factory.approval import approval_check, approve, content_hashes
from deepgym.factory.scaffold import scaffold
from deepgym.file_hashing import changes
from deepgym.registry import load_environment_dir
from tests.test_factory import _cli, _passing_report


@pytest.fixture
def frozen(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> Path:
    """A frozen set of two tasks, with names that a list has to bear."""
    folder = tmp_path / 'my tasks'
    for name in ('one/task.md', 'one/back\\slash', 'two/ # a  b.txt ', 'two/*star', '.hidden/x'):
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(name, encoding='utf-8')
    (folder / 'one/AGENTS.md').symlink_to('task.md')
    (folder / 'two/skills').symlink_to('../one')
    (folder / 'two/gone').symlink_to('nowhere')
    (folder / '.git').mkdir()
    assert _cli('freeze', str(folder)) == 0
    held = folder / 'frozen.sha256'
    assert held.stat().st_mode & 0o777 == 0o644
    names = [line.partition('  ')[2] for line in held.read_text().splitlines()]
    assert names == sorted(names)  # So the same files give the same number everywhere.
    listed = hashlib.sha256(held.read_bytes()).hexdigest()
    said = capsys.readouterr().out
    assert f'Listed 8 files of {folder} in {folder}/frozen.sha256\n' in said
    assert f'Fingerprint of the list (SHA-256): {listed}\nKeep that apart from the folder' in said
    assert f"To compare later: deepgym freeze '{folder}' --check\n" in said
    return folder


def test_a_folder_that_nobody_touched_is_as_it_was_frozen(
    frozen: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (frozen / '.git/index').touch()
    monkeypatch.chdir(frozen / 'one')

    assert _cli('freeze', '..', '--check') == 0

    listed = hashlib.sha256((frozen / 'frozen.sha256').read_bytes()).hexdigest()
    told, listed_now, compare = capsys.readouterr().out.splitlines()
    assert told == '.. is as its list says: 8 files'
    assert listed_now == f'Fingerprint of the list (SHA-256): {listed}'
    # Whoever changes a file can write the list anew, and then this is all that tells.
    assert compare.startswith('Compare that with the fingerprint that you kept or got. ')


def test_what_was_changed_added_or_removed_is_named(
    frozen: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with (frozen / 'one/task.md').open('a') as task:
        task.write(' ')
    (frozen / 'one/__pycache__').mkdir()
    (frozen / 'one/__pycache__/x.pyc').touch()
    (frozen / 'three\x1b[2J').mkdir()
    (frozen / 'three\x1b[2J/task.md').touch()
    (frozen / 'two/*star').unlink()
    (frozen / 'two/skills').unlink()
    (frozen / 'two/skills').symlink_to('../three')

    assert _cli('freeze', str(frozen), '--check') == 1

    assert capsys.readouterr().out.splitlines()[:-1] == [
        'changed: one/task.md',
        'added: one/__pycache__/x.pyc',
        'added: three\\x1b[2J/task.md',
        'added: two/skills -> ../three',
        'removed: two/*star',
        'removed: two/skills -> ../one',
        f'{frozen} is not as its list says: 1 changed, 3 added, 2 removed',
    ]


@pytest.mark.parametrize('command', [['shasum', '-a', '256'], ['sha256sum']])
def test_nobody_needs_deepgym_to_check_the_list(frozen: Path, command: list[str]) -> None:
    if not shutil.which(command[0]):
        pytest.skip(f'{command[0]} is not installed')
    check = [*command, '-c', 'frozen.sha256']
    assert subprocess.run(check, cwd=frozen, capture_output=True).returncode == 0
    (frozen / 'two/*star').write_text('other')
    assert subprocess.run(check, cwd=frozen, capture_output=True).returncode == 1


def test_a_list_is_never_replaced(frozen: Path, capsys: pytest.CaptureFixture[str]) -> None:
    before = (frozen / 'frozen.sha256').read_bytes()
    (frozen / 'new').touch()

    assert _cli('freeze', str(frozen)) == 1

    assert (
        'is there already. Delete it to freeze the folder as it is now' in capsys.readouterr().err
    )
    assert (frozen / 'frozen.sha256').read_bytes() == before


@pytest.mark.parametrize(
    ('names', 'listed', 'words', 'said'),
    [
        ([], None, [], 'has no file to freeze'),
        (['a\nb'], None, [], 'a line break, or one that is not UTF-8: a\\nb'),
        (['a\udcffb'], None, [], 'a line break, or one that is not UTF-8: a\\udcffb'),
        (['a'], None, ['--check'], 'If the folder was frozen, somebody has taken the list out. '),
        (['a'], '', ['--check'], 'Line 1 of '),
        (['a'], f'{"0" * 64}  a\n{"0" * 64} *b\n', ['--check'], 'Line 2 of '),
        (['a'], f'{"0" * 64}  ./a\n', ['--check'], 'is not one that deepgym freeze writes'),
    ],
)
def test_what_it_cannot_do_it_says(
    names: list[str],
    listed: str | None,
    words: list[str],
    said: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for name in names:
        try:
            (tmp_path / name).touch()
        except OSError:
            pytest.skip('A Mac takes no such name')
    if listed is not None:
        (tmp_path / 'frozen.sha256').write_text(listed)

    assert _cli('freeze', str(tmp_path), *words) == (2 if words else 1)

    assert said in capsys.readouterr().err
    assert (tmp_path / 'frozen.sha256').exists() == (listed is not None)


@pytest.mark.parametrize('words', [[], ['--check']])
def test_a_slip_in_the_name_of_the_folder_is_said(
    words: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _cli('freeze', str(tmp_path / 'tsaks'), *words) == (2 if words else 1)
    assert capsys.readouterr().err == f'Error: {tmp_path}/tsaks is no folder\n'


@pytest.mark.skipif(os.geteuid() == 0, reason='root may open every folder')
@pytest.mark.parametrize('words', [[], ['--check']])
def test_a_folder_that_cannot_be_read_is_not_left_out_in_silence(
    words: list[str], tmp_path: Path
) -> None:
    """With ``--check``, exit code 1 would say that somebody has changed something."""
    closed = tmp_path / 'closed'
    closed.mkdir()
    (closed / 'a').touch()
    if words:
        assert _cli('freeze', str(tmp_path)) == 0
    closed.chmod(0)
    try:
        assert _cli('freeze', str(tmp_path), *words) == (2 if words else 1)
    finally:
        closed.chmod(0o700)
    assert (tmp_path / 'frozen.sha256').exists() == bool(words)


def test_a_name_that_git_writes_in_another_way_is_the_same_name(tmp_path: Path) -> None:
    """A Mac can hold `ü` as two characters, and git makes one of them. An approval holds, too."""
    two, one = (unicodedata.normalize(form, 'Prüfung/größe.md') for form in ('NFD', 'NFC'))
    gyms = [scaffold('gym', 'function', tmp_path / name) for name in ('here', 'cloned')]
    for gym, name in zip(gyms, (two, one), strict=True):
        (gym / name).parent.mkdir()
        (gym / name).write_text('x')
    approve(gyms[0], _passing_report(), 'Jane', content_hashes(gyms[0]), [])
    shutil.copy(gyms[0] / 'approval.json', gyms[1])
    assert _cli('freeze', str(gyms[0])) == 0
    shutil.copy(gyms[0] / 'frozen.sha256', gyms[1])

    assert _cli('freeze', str(gyms[1]), '--check') == 0
    assert approval_check(gyms[1]).status == 'pass'


def test_two_files_whose_names_only_look_the_same_are_two() -> None:
    """Linux holds them side by side. A list, or an approval, may not pass over one of them."""
    two, one = (unicodedata.normalize(form, 'ü/größe.md') for form in ('NFD', 'NFC'))
    half = f'{two.partition("/")[0]}/{one.partition("/")[2]}'
    for old, new in ((one, two), (two, one)):
        assert not any(changes({old: 'a'}, {new: 'a'}).values())
        assert changes({old: 'a'}, {new: 'b'})['changed'] == [old]
        assert changes({old: 'a'}, {one: 'a', two: 'a'})['added'] == [new]
        assert changes({one: 'a', two: 'a'}, {old: 'a'})['removed'] == [new]
    assert changes({one: 'a', two: 'b'}, {one: 'a', two: 'c'})['changed'] == [two]
    assert len(changes({one: 'a', two: 'a'}, {half: 'a'})['removed']) == 1


@pytest.mark.skipif(os.geteuid() == 0, reason='root may enter every folder')
def test_a_file_that_cannot_be_reached_is_not_left_out_in_silence(tmp_path: Path) -> None:
    (tmp_path / 'listed').mkdir()
    (tmp_path / 'listed/a').touch()
    (tmp_path / 'listed').chmod(0o444)
    try:
        assert _cli('freeze', str(tmp_path)) == 1
    finally:
        (tmp_path / 'listed').chmod(0o700)


def test_the_list_changes_nothing_for_one_environment(tmp_path: Path) -> None:
    """Its approval still holds, and no agent starts with the list."""
    gym = scaffold('gym', 'multi-turn', tmp_path)
    before = load_environment_dir(gym)
    approve(gym, _passing_report(), 'Jane', content_hashes(gym), [])

    assert _cli('freeze', str(gym)) == 0

    assert approval_check(gym).status == 'pass'
    assert load_environment_dir(gym) == before
