"""The check ``reference_hidden`` on a Git repository where an answer runs: whether its history has
the fix, which its working tree need not show."""

import subprocess
from dataclasses import asdict
from pathlib import Path

import pytest

from deepgym.core import DeepGym
from deepgym.qa import reach_probe
from deepgym.qa.solution_signs import blob_id, solution_signs
from deepgym.registry import load_environment_dir
from deepgym.solution_runtime import apply_patch
from tests.reach_places import FIXES, OLD, look_around, patch_gym

FIXED = FIXES['two lines']


def _git(repo: Path, *args: str) -> str:
    settings = ('user.name=x', 'user.email=x@example.com')
    settings += ('maintenance.auto=false',)  # else its lock can be in the way of a clone
    argv = ['git', '-C', str(repo), *(word for item in settings for word in ('-c', item)), *args]
    return subprocess.run(argv, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def clone(tmp_path: Path) -> Path:
    """The project where an answer runs, checked out before the fix that its history has."""
    repo = tmp_path / 'app'
    repo.mkdir()
    _git(repo, 'init', '-q')
    for text in (OLD, FIXED):
        (repo / 'plan.py').write_text(text)
        _git(repo, 'add', '.')
        _git(repo, 'commit', '-qm', 'a version')
    _git(repo, 'checkout', '-q', 'HEAD^')
    return repo


def _histories(gym: Path, place: Path) -> list[str]:
    """The repositories below *place* that keep the solution of *gym*, which no file there has."""
    env = load_environment_dir(gym)
    reference = env.reference_solution or ''
    signs = solution_signs(env, reference, apply_patch(reference, env.patch_files))
    found = reach_probe.look([asdict(sign) for sign in signs], [], [str(place)])
    assert not found['copies'] and not found['versions']
    return found['histories']


@pytest.mark.parametrize('packed', [False, True])
def test_a_fix_in_the_history_is_found(tmp_path: Path, clone: Path, packed: bool) -> None:
    if packed:
        _git(clone, 'gc', '-q', '--prune=now')
        assert not list((clone / '.git/objects').glob('??/*'))
    gym = patch_gym(tmp_path, OLD, FIXED)
    assert _histories(gym, tmp_path) == [str(clone / '.git')]


def test_the_history_of_a_bare_repository_counts_too(tmp_path: Path, clone: Path) -> None:
    _git(tmp_path, 'clone', '-q', '--bare', str(clone), 'mirror')
    gym = patch_gym(tmp_path, OLD, FIXED)
    assert _histories(gym, tmp_path / 'mirror') == [str(tmp_path / 'mirror')]


def test_a_history_that_ends_before_the_fix_is_none(tmp_path: Path, clone: Path) -> None:
    _git(clone, 'branch', 'old')
    _git(tmp_path, 'clone', '-q', '--depth', '1', '--branch', 'old', f'file://{clone}', 'cut')
    gym = patch_gym(tmp_path, OLD, FIXED)
    assert _histories(gym, tmp_path / 'cut') == []


def test_every_file_of_a_pack_is_found_and_no_other(tmp_path: Path, clone: Path) -> None:
    texts = [f'{number}\n' for number in range(1500)]
    for text in texts[:1000]:
        (clone / f'{text.strip()}.txt').write_text(text)
    _git(clone, 'add', '.')
    _git(clone, 'commit', '-qm', 'many files')
    _git(clone, 'gc', '-q', '--prune=now')

    ids = [bytes.fromhex(blob_id(text.encode())) for text in texts]
    kept = [reach_probe._keeps(str(clone / '.git'), blob) for blob in ids]

    assert kept == [True] * 1000 + [False] * 500
    assert {blob[0] for blob in ids[:1000]} >= {0, 255}, 'the edges of the index are tried'


@pytest.mark.parametrize('what', ['objects', 'pack'])
def test_a_history_that_an_answer_cannot_read_is_none(
    tmp_path: Path, clone: Path, what: str
) -> None:
    if what == 'pack':
        _git(clone, 'gc', '-q', '--prune=now')
        (locked,) = (clone / '.git/objects/pack').glob('*.pack')
    else:
        locked = clone / '.git/objects'
    mode = locked.stat().st_mode
    locked.chmod(0)
    try:
        assert _histories(patch_gym(tmp_path, OLD, FIXED), tmp_path) == []
    finally:
        locked.chmod(mode)


def test_the_check_names_the_history(tmp_path: Path, clone: Path, local_dg: DeepGym) -> None:
    gym = patch_gym(tmp_path, OLD, FIXED)
    hidden = look_around(gym, clone, local_dg, {})['reference_hidden']
    assert hidden.status == 'fail'
    assert hidden.details == (
        f'an answer can read the solution in the Git history in {clone.resolve()}/.git, so the '
        'gym tests nothing here. Run it where the packages are that its code needs, but not the '
        'solution'
    )


def test_a_file_has_the_id_that_git_gives_it(tmp_path: Path, clone: Path) -> None:
    text = 'f\u00e4llig = 1\n'
    (clone / 'words.py').write_text(text, encoding='utf-8')
    assert blob_id(text.encode()) == _git(clone, 'hash-object', 'words.py')
    _git(tmp_path, 'init', '-q', '--object-format=sha256', 'other')
    ids = _git(tmp_path / 'other', 'hash-object', str(clone / 'words.py'))
    assert blob_id(text.encode(), sha256=True) == ids
