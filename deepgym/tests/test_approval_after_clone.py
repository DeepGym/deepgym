"""An approval travels with its folder: it holds for a clone on a machine with another umask."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from deepgym.factory.approval import APPROVAL_FILE, approval_check, approve, content_hashes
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
    git = ['git', '-C', str(gym.parent), '-c', 'user.name=a', '-c', 'user.email=a@b.c']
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
