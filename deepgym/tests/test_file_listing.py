"""Tests for deepgym.file_listing: the listing script run for real, its parser and the diff."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from deepgym.file_listing import (
    LISTING_SCRIPT,
    ChangedFile,
    FileStat,
    changed_files,
    parse_listing,
)


def _run(*roots: Path) -> subprocess.CompletedProcess[str]:
    """Run LISTING_SCRIPT over *roots* the way a sandbox runs it."""
    return subprocess.run(
        [sys.executable, '-I', '-c', LISTING_SCRIPT, *map(str, roots)],
        capture_output=True,
        text=True,
        timeout=60,  # a script that opened a FIFO would wait forever
    )


def _list(*roots: Path) -> dict[str, FileStat]:
    """Return what LISTING_SCRIPT lists under *roots*."""
    done = _run(*roots)
    assert done.returncode == 0, done.stderr
    return parse_listing(done.stdout)


def _stat(path: Path) -> FileStat:
    status = path.lstat()
    return FileStat(status.st_size, status.st_mtime_ns)


class TestListingScript:
    """LISTING_SCRIPT lists the regular files under its roots and follows no link."""

    def test_lists_every_regular_file_with_its_size_and_time(self, tmp_path: Path) -> None:
        work, home = tmp_path / 'work', tmp_path / 'home'
        files = {
            work / 'out.txt': b'hello\n',
            work / 'empty': b'',
            home / 'Desktop' / 'deep' / 'sheet.xlsx': b'x' * 2048,
        }
        for path, content in files.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)

        listed = _list(work, home)

        assert listed == {str(path): _stat(path) for path in files}
        assert [listed[str(path)].size for path in files] == [6, 0, 2048]

    def test_lists_no_link_fifo_or_folder_and_follows_no_linked_folder(
        self, tmp_path: Path
    ) -> None:
        root, outside = tmp_path / 'root', tmp_path / 'outside'
        (root / 'folder').mkdir(parents=True)
        outside.mkdir()
        (outside / 'secret.txt').write_text('s')
        (root / 'real.txt').write_text('r')
        (root / 'link.txt').symlink_to(root / 'real.txt')
        (root / 'dangling').symlink_to(root / 'missing')
        (root / 'linked_folder').symlink_to(outside, target_is_directory=True)
        os.mkfifo(root / 'pipe')

        assert _list(root) == {str(root / 'real.txt'): _stat(root / 'real.txt')}

    def test_a_missing_root_is_skipped(self, tmp_path: Path) -> None:
        (tmp_path / 'a.txt').write_text('a')

        assert _list(tmp_path / 'missing') == {}
        assert _list(tmp_path / 'missing', tmp_path) == {
            str(tmp_path / 'a.txt'): _stat(tmp_path / 'a.txt')
        }

    def test_a_root_that_is_a_link_is_not_followed(self, tmp_path: Path) -> None:
        real = tmp_path / 'real'
        real.mkdir()
        (real / 'a.txt').write_text('a')
        (tmp_path / 'link').symlink_to(real, target_is_directory=True)

        assert _list(tmp_path / 'link') == {}

    def test_a_name_that_is_not_utf8_comes_back_as_valid_text(self, tmp_path: Path) -> None:
        name = os.fsencode(tmp_path) + b'/caf\xe9.txt'
        try:
            Path(os.fsdecode(name)).write_bytes(b'x')
        except OSError as exc:
            pytest.skip(f'this file system refuses a name that is not UTF-8: {exc}')

        assert list(_list(tmp_path)) == [f'{tmp_path}/caf\\xe9.txt']

    def test_a_name_that_spells_an_escape_reads_apart_from_the_bytes_it_spells(
        self, tmp_path: Path
    ) -> None:
        # The name is the four characters backslash, x, e, 9: no file system refuses it.
        (tmp_path / 'caf\\xe9.txt').write_bytes(b'hidden?')
        try:  # the byte 0xE9 itself, which a Mac refuses as a name
            Path(os.fsdecode(os.fsencode(tmp_path) + b'/caf\xe9.txt')).write_bytes(b'x')
        except OSError:
            expected = [f'{tmp_path}/caf\\\\xe9.txt']
        else:
            expected = [f'{tmp_path}/caf\\\\xe9.txt', f'{tmp_path}/caf\\xe9.txt']

        assert sorted(_list(tmp_path)) == expected

    def test_no_two_paths_are_written_alike(self) -> None:
        script: dict[str, object] = {'__name__': 'not run'}
        exec(LISTING_SCRIPT, script)  # defines shown, and walks nothing
        shown = script['shown']

        names = [b'caf\xe9.txt', b'caf\\xe9.txt', b'caf\\\\xe9.txt', b'a\\b', 'café'.encode()]
        written = [shown(name) for name in names]  # type: ignore[operator]

        assert written == ['caf\\xe9.txt', 'caf\\\\xe9.txt', 'caf\\\\\\\\xe9.txt', 'a\\\\b', 'café']
        assert len(set(written)) == len(names)

    def test_an_entry_that_vanishes_mid_walk_is_skipped(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        (tmp_path / 'gone_folder').mkdir()
        (tmp_path / 'gone.txt').write_text('g')
        (tmp_path / 'kept.txt').write_text('k')
        scandir = os.scandir

        def vanishing(folder: int) -> list[os.DirEntry[str]]:
            """Read *folder* as os.scandir does, then delete its entries named gone*."""
            found = list(scandir(folder))
            for entry in found:
                if entry.name.startswith('gone'):
                    (os.rmdir if entry.is_dir() else os.unlink)(entry.name, dir_fd=folder)
            return found

        monkeypatch.setattr(os, 'scandir', vanishing)
        monkeypatch.setattr(sys, 'argv', ['-c', str(tmp_path)])

        exec(LISTING_SCRIPT, {'__name__': '__main__'})  # as python -c runs it

        assert parse_listing(capsys.readouterr().out) == {
            str(tmp_path / 'kept.txt'): _stat(tmp_path / 'kept.txt')
        }

    def test_a_folder_swapped_for_a_link_mid_walk_is_not_entered(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        root, outside = tmp_path / 'root', tmp_path / 'outside'
        (root / 'swapped').mkdir(parents=True)
        outside.mkdir()
        (outside / 'secret.txt').write_text('s')
        (root / 'kept.txt').write_text('k')
        scandir = os.scandir

        def swapping(folder: int) -> list[os.DirEntry[str]]:
            """Read *folder* as os.scandir does, then put a link to *outside* in the place of
            its folder named swapped."""
            found = list(scandir(folder))
            if any(entry.name == 'swapped' for entry in found):
                (root / 'swapped').rmdir()
                (root / 'swapped').symlink_to(outside, target_is_directory=True)
            return found

        monkeypatch.setattr(os, 'scandir', swapping)
        monkeypatch.setattr(sys, 'argv', ['-c', str(root)])

        exec(LISTING_SCRIPT, {'__name__': '__main__'})  # as python -c runs it

        assert parse_listing(capsys.readouterr().out) == {
            str(root / 'kept.txt'): _stat(root / 'kept.txt')
        }

    @pytest.mark.skipif(os.geteuid() == 0, reason='root can read any folder')
    def test_a_folder_it_cannot_read_ends_it_with_the_error_and_no_listing(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / 'a.txt').write_text('a')
        locked = tmp_path / 'locked'
        locked.mkdir(mode=0o000)

        try:
            done = _run(tmp_path)
        finally:
            locked.chmod(0o700)

        assert (done.returncode, done.stdout) == (1, '')
        assert 'PermissionError' in done.stderr

    def test_a_file_rewritten_at_the_same_size_shows_as_changed(self, tmp_path: Path) -> None:
        path = tmp_path / 'sheet.xlsx'
        path.write_bytes(b'old')
        before = _list(tmp_path)
        path.write_bytes(b'new')
        os.utime(path, ns=(0, before[str(path)].mtime_ns + 1))

        changes = changed_files(before, _list(tmp_path))

        assert changes == (ChangedFile(path=str(path), change='changed', size_bytes=3),)


class TestParseListing:
    """parse_listing reads a whole listing and refuses one that is cut or not a listing."""

    def test_reads_each_file_line(self) -> None:
        output = '["/w/a.txt", 3, 17]\n["/h/caf\\\\xe9", 0, 18]\n{"files": 2}\n'

        assert parse_listing(output) == {
            '/w/a.txt': FileStat(size=3, mtime_ns=17),
            '/h/caf\\xe9': FileStat(size=0, mtime_ns=18),
        }

    def test_reads_a_listing_of_no_files(self) -> None:
        assert parse_listing('{"files": 0}\n') == {}

    @pytest.mark.parametrize(
        'output',
        [
            '',
            '["/w/a.txt", 3, 17]\n["/w/b.txt", 4, 18]\n',
            '["/w/a.txt", 3, 17]\n{"files": 2}\n',
            '["/w/a.txt", 3, 17]\n{"files": 1}\nsudo: unable to resolve host\n',
            'sudo: unable to resolve host\n["/w/a.txt", 3, 17]\n{"files": 2}\n',
            '["/w/a.txt", 3]\n{"files": 1}\n',
            '["/w/a.txt", "3", 17]\n{"files": 1}\n',
            '17\n{"files": 1}\n',
            '["/w/a.txt", 3, 17]\n["/w/a.txt", 4, 18]\n{"files": 2}\n',
        ],
        ids=[
            'empty',
            'no_count_line',
            'wrong_count',
            'text_after_the_count',
            'text_before_the_files',
            'short_file_line',
            'size_not_a_number',
            'not_a_file_line',
            'one_path_twice',
        ],
    )
    def test_refuses_what_is_not_a_whole_listing(self, output: str) -> None:
        with pytest.raises(ValueError):
            parse_listing(output)


class TestChangedFiles:
    """changed_files names what was created, changed or deleted, and nothing else."""

    def test_reports_created_changed_and_deleted_files_sorted_by_path(self) -> None:
        before = {
            '/w/kept': FileStat(1, 10),
            '/w/grown': FileStat(1, 10),
            '/w/touched': FileStat(1, 10),
            '/w/removed': FileStat(4, 10),
        }
        after = {
            '/w/touched': FileStat(1, 11),
            '/w/new': FileStat(3, 12),
            '/w/kept': FileStat(1, 10),
            '/w/grown': FileStat(2, 10),
        }

        assert changed_files(before, after) == (
            ChangedFile(path='/w/grown', change='changed', size_bytes=2),
            ChangedFile(path='/w/new', change='created', size_bytes=3),
            ChangedFile(path='/w/removed', change='deleted', size_bytes=None),
            ChangedFile(path='/w/touched', change='changed', size_bytes=1),
        )

    def test_reports_nothing_when_nothing_changed(self) -> None:
        listing = {'/w/a': FileStat(1, 10)}

        assert changed_files(listing, dict(listing)) == ()
