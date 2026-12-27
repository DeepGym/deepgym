"""Before its CLI starts, a build removes the login copy each ended build left in its home, and
only that: never what a link names, and never in a way that stops the build."""

import errno
import os
from pathlib import Path

import pytest

from deepgym.factory import builder_credentials, builder_steps
from deepgym.factory.builder import build
from deepgym.factory.builder_credentials import remove_left_logins
from tests import test_builder
from tests.test_builder import _install

source = test_builder.source  # The same fixture, bound here so pytest finds it by name.
pytestmark = test_builder.pytestmark  # The host's CLI homes are the test's, as there.


def _left(builds_dir: Path, name: str = 'a' * 32, *, lock: bool = True) -> Path:
    """The copy a killed build left in its home, with a free lock file when *lock*."""
    home = builds_dir / name / 'home'
    home.mkdir(parents=True)
    (home / 'auth.json').write_text('{}')
    if lock:
        (builds_dir / f'{name}.lock').touch()
    return home / 'auth.json'


def _built(agent: str, source: Path, tmp_path: Path) -> None:
    """Run a build whose stand-in CLI exits with code 17."""
    with pytest.raises(ValueError, match='exited with code 17'):
        build(str(source), agent, tmp_path / 'output', headless=True, mode='docker')


def test_a_killed_builds_copy_is_gone_before_the_next_cli_starts(
    tmp_path: Path, source: Path, monkeypatch: pytest.MonkeyPatch, builds_dir: Path
) -> None:
    _install('codex', source, 'crash', tmp_path, monkeypatch)
    left = _left(builds_dir)
    there: list[bool] = []
    run = builder_steps.run_cli

    def starting(*args: object, **kwargs: object) -> object:
        there.append(left.exists())
        return run(*args, **kwargs)

    monkeypatch.setattr(builder_steps, 'run_cli', starting)
    _built('codex', source, tmp_path)
    assert there == [False]


def test_a_claude_build_removes_the_copy_a_killed_codex_build_left(
    tmp_path: Path, source: Path, monkeypatch: pytest.MonkeyPatch, builds_dir: Path
) -> None:
    _install('claude', source, 'crash', tmp_path, monkeypatch)
    left = _left(builds_dir)
    _built('claude', source, tmp_path)
    assert not left.exists()


def test_a_copy_whose_build_has_no_lock_file_is_removed(builds_dir: Path) -> None:
    left = _left(builds_dir, lock=False)
    remove_left_logins()
    assert not left.exists()


def test_the_sweep_leaves_a_folder_that_is_not_a_build(
    tmp_path: Path, source: Path, monkeypatch: pytest.MonkeyPatch, builds_dir: Path
) -> None:
    _install('codex', source, 'crash', tmp_path, monkeypatch)
    other = _left(builds_dir, 'not-a-build', lock=False)
    _built('codex', source, tmp_path)
    assert other.exists()


def test_the_sweep_leaves_a_link_and_what_it_names(
    tmp_path: Path,
    source: Path,
    monkeypatch: pytest.MonkeyPatch,
    builds_dir: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A build writes its copy as a file, so a link in its place is not one."""
    _install('codex', source, 'crash', tmp_path, monkeypatch)
    target = tmp_path / 'elsewhere.json'
    target.write_text('{}')
    link = _left(builds_dir)
    link.unlink()
    link.symlink_to(target)
    _built('codex', source, tmp_path)
    assert link.is_symlink() and target.read_text() == '{}'
    assert f'Skipping {link}: it, its home or its build folder is a link' in caplog.text


@pytest.mark.parametrize('linked', ['home', 'build folder'])
def test_the_sweep_never_follows_a_link(
    linked: str, tmp_path: Path, builds_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A build's home that links to a Codex home, or its folder that links to one with a home
    in it: the login there is not a copy, and it stays."""
    host = tmp_path / 'host'  # Stand-ins, never the real ~/.codex.
    build_dir = builds_dir / ('a' * 32)
    if linked == 'home':
        login = host / '.codex' / 'auth.json'
        build_dir.mkdir(parents=True)
        (build_dir / 'home').symlink_to(login.parent)
    else:
        login = host / 'home' / 'auth.json'
        builds_dir.mkdir()
        build_dir.symlink_to(host)
    login.parent.mkdir(parents=True)
    login.write_text('{"tokens": {}}')

    remove_left_logins()

    assert login.read_text() == '{"tokens": {}}'
    assert f'Skipping {build_dir / "home/auth.json"}: ' in caplog.text


def test_a_link_put_in_the_place_of_a_copy_after_the_check_is_not_followed(
    tmp_path: Path, builds_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Between the sweep's check and its removal, a link can take the copy's place: the file
    it names stays."""
    target = tmp_path / 'elsewhere.json'
    target.write_text('{}')
    left = _left(builds_dir)
    checked = builder_credentials.left_in_homes(builds_dir, 'auth.json')

    def swapped(directory: Path, name: str) -> list[Path]:
        left.unlink()
        left.symlink_to(target)
        return checked

    monkeypatch.setattr(builder_credentials, 'left_in_homes', swapped)
    remove_left_logins()
    assert target.read_text() == '{}'


def test_a_folder_in_the_place_of_a_copy_does_not_stop_the_build(
    tmp_path: Path,
    source: Path,
    monkeypatch: pytest.MonkeyPatch,
    builds_dir: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _install('codex', source, 'crash', tmp_path, monkeypatch)
    folder = _left(builds_dir)
    folder.unlink()
    folder.mkdir()
    _built('codex', source, tmp_path)
    assert folder.is_dir() and f'Skipping {folder}: it is not a file' in caplog.text


@pytest.mark.skipif(os.geteuid() == 0, reason='root may write a folder that is read-only')
def test_a_copy_the_sweep_cannot_remove_does_not_stop_the_build(
    tmp_path: Path,
    source: Path,
    monkeypatch: pytest.MonkeyPatch,
    builds_dir: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A dead build's home that cannot be written: the sweep logs its copy, and the build goes
    on to start its CLI."""
    _install('codex', source, 'crash', tmp_path, monkeypatch)
    left = _left(builds_dir)
    left.parent.chmod(0o500)
    try:
        _built('codex', source, tmp_path)
    finally:
        left.parent.chmod(0o700)
    assert left.exists() and f'Could not remove the login copy {left}: ' in caplog.text


def test_the_sweep_goes_on_past_a_copy_it_cannot_remove(
    builds_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whichever copy the sweep meets first cannot be removed, for a reason other than its
    permissions: it still removes the other."""
    copies = {_left(builds_dir), _left(builds_dir, 'b' * 32)}
    unlink = Path.unlink
    failed: list[Path] = []

    def first_fails(path: Path, missing_ok: bool = False) -> None:
        if not failed:
            failed.append(path)
            raise OSError(errno.EBUSY, os.strerror(errno.EBUSY), str(path))
        unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr(Path, 'unlink', first_fails)
    remove_left_logins()
    assert {path for path in copies if path.exists()} == set(failed)
