"""An approval travels with its folder: it holds for a clone on a machine with another umask."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import unicodedata
from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest

from deepgym.exceptions import DeepGymError
from deepgym.factory.approval import (
    APPROVAL_FILE,
    _each_once,
    approval_check,
    approve,
    content_hashes,
    snapshot,
)
from deepgym.factory.scaffold import scaffold
from tests.test_factory import _passing_report


@pytest.fixture
def approved(tmp_path: Path) -> Path:
    """An approved environment in a repository, with the permissions that umask 022 gives. Only its
    owner may read one of the files and two folders, one of which is empty."""
    gym = scaffold('gym', 'function', tmp_path / 'first')
    for name in ('run.sh', 'key.json'):
        (gym / name).write_text('echo hello\n', encoding='utf-8')
    (gym / 'controls/open').mkdir()  # `deepgym settle` leaves it if an answer moves on.
    for path in gym.rglob('*'):
        path.chmod(0o755 if path.is_dir() or path.name == 'run.sh' else 0o644)
    (gym / 'key.json').chmod(0o640)
    for name in ('controls/open', 'controls'):
        (gym / name).chmod(0o700)
    approve(gym, _passing_report(), 'Jane', content_hashes(gym), [])
    # A commit starts `git maintenance` in the background. Its lock comes and goes in .git/objects,
    # and a clone of the folder that meets it fails.
    settings = ('user.name=a', 'user.email=a@b.c', 'maintenance.auto=false')
    git = ['git', '-C', str(gym.parent), *(word for item in settings for word in ('-c', item))]
    for words in (['init', '-q'], ['add', '.'], ['commit', '-qm', 'x']):
        subprocess.run([*git, *words], check=True)
    return gym


def _clone(gym: Path, umask: int) -> Path:
    """*gym* as somebody with this *umask* gets it."""
    folder = gym.parent.with_name(f'clone {umask:o}')
    subprocess.run(['git', 'clone', '-q', str(gym.parent), str(folder)], check=True, umask=umask)
    return folder / gym.name


@pytest.mark.parametrize('umask', [0o022, 0o002, 0o027, 0o077])
def test_it_holds_whatever_the_umask_of_whoever_clones(approved: Path, umask: int) -> None:
    clone = _clone(approved, umask)
    controls = clone / 'controls'  # A shared folder on Linux gives new ones a bit of this kind.
    controls.chmod(controls.stat().st_mode | 0o1000)

    assert (clone / 'task.md').stat().st_mode & 0o777 == 0o666 & ~umask
    assert controls.stat().st_mode & 0o1000
    check = approval_check(clone)
    assert check.status == 'pass'
    # An image copies that, so an answer in it could read them. The other way round none can.
    opened = '; other users could not read these then, and can here: controls, key.json. If your '
    assert (opened in check.details) == (umask in (0o022, 0o002))
    assert ('could not read' in check.details) == (opened in check.details)
    assert 'could not read' not in approval_check(approved).details


@pytest.mark.parametrize('umask', [0o022, 0o002, 0o077])
def test_what_is_different_is_named_and_nothing_else(approved: Path, umask: int) -> None:
    clone = _clone(approved, umask)
    with (clone / 'task.md').open('a', encoding='utf-8') as task:
        task.write(' ')
    (clone / 'metadata.json').chmod(0o654)  # Any of the three execute bits.
    (clone / 'run.sh').chmod(0o644)
    (clone / 'variants.py').chmod(0o4644)  # No umask decides that.
    shutil.rmtree(clone / 'controls/must_pass')
    (clone / 'data').mkdir()

    check = approval_check(clone)

    assert check.status == 'fail'
    assert (
        '(changed: metadata.json, run.sh, task.md, variants.py; added: data; '
        'removed: controls/must_pass/decimal_parse.py)'
    ) in check.details


def test_a_record_is_written_as_deepgym_0_8_22_wrote_it(approved: Path) -> None:
    """So each of the two reads the approvals of the other."""
    hashes = json.loads((approved / APPROVAL_FILE).read_text(encoding='utf-8'))['hashes']
    script, task = (
        hashlib.sha256((approved / name).read_bytes()).hexdigest() for name in ('run.sh', 'task.md')
    )

    assert (hashes['run.sh'], hashes['task.md']) == (f'{script} 755', f'{task} 644')
    assert hashes['controls'] == 'directory 700'


def _saved_and_typed(name: str) -> list[str]:
    """*name* as apps on a Mac save it, with `ü` as two characters, and as a keyboard types it."""
    return [unicodedata.normalize(form, name) for form in ('NFD', 'NFC')]


def _gym(folder: Path, names: Sequence[str], listed: str) -> Path:
    """A gym with a file of each of *names*, which are one file on a Mac. Its metadata.json lists
    *listed* for the verifier."""
    gym = scaffold('gym', 'function', folder)
    metadata = json.loads((gym / 'metadata.json').read_text(encoding='utf-8'))
    metadata['support_files'].append(listed)
    (gym / 'metadata.json').write_text(json.dumps(metadata), encoding='utf-8')
    for name in names:
        (gym / name).parent.mkdir(exist_ok=True)
        (gym / name).write_text('x', encoding='utf-8')
    return gym


@pytest.mark.parametrize(
    ('name', 'listed'), [('data/größe.txt', 'data/größe.txt'), ('Prüfung/a.txt', 'Prüfung')]
)
def test_a_support_file_that_has_two_names_on_a_mac_is_one_file(
    tmp_path: Path, name: str, listed: str
) -> None:
    """An approval has it as it was saved and as metadata.json lists it. A clone has the second."""
    saved, typed = _saved_and_typed(name)
    gym = _gym(tmp_path / 'here', [saved, typed], listed)
    clone = _gym(tmp_path / 'clone', [typed], listed)
    hashes = content_hashes(gym)
    approve(gym, _passing_report(), 'Jane', hashes, [])
    shutil.copy(gym / APPROVAL_FILE, clone)

    assert hashes[saved] == hashes[typed]
    assert [approval_check(folder).status for folder in (gym, clone)] == ['pass', 'pass']
    (clone / typed).write_text('y', encoding='utf-8')
    assert f'(changed: {saved})' in approval_check(clone).details
    (clone / typed).unlink()
    assert f'(removed: {saved})' in approval_check(clone).details


def test_files_whose_names_look_the_same_stay_as_many() -> None:
    """Linux can hold them. Only a support file has a second name, and only for the same content."""
    saved, typed = _saved_and_typed('data/größe für alle.txt')
    same, other = {saved: 'a', typed: 'a'}, {saved: 'a', typed: 'b'}
    three = same | {typed.replace('ü', 'u\u0308'): 'b'}
    for hashes, listed in ((same, []), (same, ['data']), (other, [typed]), (three, [typed])):
        assert _each_once(hashes, listed) == hashes
    assert _each_once(same, [typed]) == {saved: 'a'}


def test_a_name_that_is_there_once_is_not_looked_up() -> None:
    """The list of the support files can have thousands."""

    def unread() -> Iterator[str]:
        yield pytest.fail('the list was read')

    hashes = {'data/größe.txt': 'a', 'data/other.txt': 'a'}
    assert _each_once(hashes, unread()) == hashes


@pytest.mark.parametrize(
    'listed',
    [None, 'repo', '.git/HEAD', '.git', 'repo/../.git/HEAD', '../gym/.git/HEAD'],
)
def test_the_gyms_own_history_is_in_the_copy_only_if_the_verifier_needs_it(
    tmp_path: Path, listed: str | None
) -> None:
    """Git can change it while it is copied. A repository deeper down is a part of the task."""
    gym = scaffold('gym', 'function', tmp_path)
    for folder in (gym, gym / 'repo'):
        (folder / '.git').mkdir(parents=True)
        (folder / '.git/HEAD').write_text('ref: refs/heads/main\n')
    if listed:
        _list(gym, listed)

    with snapshot(gym) as copy:
        assert (copy / '.git').exists() == (listed not in (None, 'repo'))
        assert (copy / 'repo/.git/HEAD').is_file()
        assert content_hashes(copy) == content_hashes(gym)


@pytest.mark.parametrize('link', ['.git', '.git/hooks'])
def test_a_link_in_the_gyms_own_history_does_not_stop_an_approval(
    tmp_path: Path, link: str
) -> None:
    gym = scaffold('gym', 'function', tmp_path)
    (gym / link).parent.mkdir(exist_ok=True)
    (gym / link).symlink_to(tmp_path)

    with snapshot(gym) as copy:
        assert content_hashes(copy) == content_hashes(gym)


def test_a_listed_file_that_links_to_itself_is_named_as_a_link(tmp_path: Path) -> None:
    gym = scaffold('gym', 'function', tmp_path)
    (gym / 'loop').symlink_to('loop')
    _list(gym, 'loop')

    with pytest.raises(DeepGymError, match=r"without symlinks, but .* has \['loop'\]"):
        with snapshot(gym):
            pass


def _list(gym: Path, support_file: str) -> None:
    """Let the metadata of *gym* list this one."""
    path = gym / 'metadata.json'
    path.write_text(json.dumps({**json.loads(path.read_text()), 'support_files': [support_file]}))
