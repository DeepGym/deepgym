"""The grader's unpack of a Windows capture (deepgym.workdir_unpack), on archives built here:
one parser for the checks and the unpack, within its limits, refusing anything but its one
gzip member, its tar, and files and folders inside the target."""

import gzip
import io
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from deepgym import workdir_unpack
from deepgym.harbor import artifacts
from deepgym.workdir_unpack import LIMIT_EXIT, LimitError, unpack

FILES, SIZE = 10, 1 << 20


def _member(name: str, data: bytes = b'', kind: bytes = tarfile.REGTYPE, **attrs: object) -> tuple:
    info = tarfile.TarInfo(name)
    info.type, info.size = kind, len(data)
    for attr, value in attrs.items():
        setattr(info, attr, value)
    return info, data


def _tar(*members: tuple, end: bool = True) -> bytes:
    """A tar of *members*, ending with its end-of-archive blocks, or cut before them."""
    buffer = io.BytesIO()
    archive = tarfile.open(fileobj=buffer, mode='w', format=tarfile.PAX_FORMAT)
    for info, data in members:
        archive.addfile(info, io.BytesIO(data))
    if end:
        archive.close()
    return buffer.getvalue()


def _unpacked(archive: bytes, target: Path) -> None:
    target.mkdir()
    unpack(io.BytesIO(archive), target, FILES, SIZE)


def run_standalone(
    archive: bytes, target: Path, files: int, size: int, prelude: str = ''
) -> tuple[int, int]:
    """Run the unpacker on *archive* as the grader does, in a process of its own, after the
    code *prelude*; return its exit code and its peak memory in MiB."""
    source = Path(workdir_unpack.__file__).read_text(encoding='utf-8')
    measured = (
        f'{prelude}\nimport resource, sys\ntry:\n    exec({source!r}, {{"__name__": "__main__"}})\n'
        'finally:  # on Linux, ru_maxrss counts the parent too (exec keeps it): VmHWM is ours\n'
        '    try:\n'
        '        peak = int(open("/proc/self/status").read().split("VmHWM:")[1].split()[0])\n'
        '    except OSError:  # no /proc: macOS, whose ru_maxrss is in bytes\n'
        '        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss >> 10\n'
        '    print("peak", peak)\n'
    )
    target.mkdir()
    ran = subprocess.run(
        [sys.executable, '-I', '-S', '-c', measured, str(files), str(size), str(target)],
        input=archive, capture_output=True, timeout=60, check=False,
    )  # fmt: skip
    return ran.returncode, int(ran.stdout.rsplit(b'peak ', 1)[1]) >> 10  # KiB to MiB


NOTES = _member('notes.txt', b'hello', mode=0o644)


def test_a_work_folder_unpacks_with_its_files_and_folders(tmp_path: Path) -> None:
    archive = gzip.compress(_tar(
        _member('./', kind=tarfile.DIRTYPE), _member('notes', kind=tarfile.DIRTYPE),
        _member('notes/a.txt', b'hello', mode=0o644), _member('run.cmd', b'@echo off', mode=0o755),
    ))  # fmt: skip
    _unpacked(archive, tmp_path / 'work')

    assert (tmp_path / 'work' / 'notes' / 'a.txt').read_bytes() == b'hello'
    assert (tmp_path / 'work' / 'run.cmd').stat().st_mode & 0o777 == 0o755
    assert (tmp_path / 'work' / 'notes' / 'a.txt').stat().st_mode & 0o777 == 0o644


@pytest.mark.parametrize(
    'archive',
    [
        _tar(*(_member(f'f{n}', b'x') for n in range(FILES + 1))),  # too many files
        _tar(*(_member(f'd{n}', kind=tarfile.DIRTYPE) for n in range(FILES)), NOTES),  # folders
        _tar(_member('big', b'x' * (SIZE + 1))),  # too many bytes
        _tar(NOTES) + bytes(2 * SIZE),  # a tar of zeros past twice the bytes
    ],
    ids=['files', 'files and folders', 'bytes', 'tar'],
)
def test_an_archive_past_a_limit_is_refused(tmp_path: Path, archive: bytes) -> None:
    with pytest.raises(LimitError):
        _unpacked(gzip.compress(archive), tmp_path / 'work')


def test_an_archive_exactly_at_its_limits_unpacks(tmp_path: Path) -> None:
    sizes = [SIZE // FILES] * (FILES - 1)
    sizes.append(SIZE - sum(sizes))  # FILES members, SIZE bytes in all
    _unpacked(gzip.compress(_tar(*(_member(f'f{n}', b'x' * s) for n, s in enumerate(sizes)))),
              tmp_path / 'work')  # fmt: skip

    assert sum(path.stat().st_size for path in (tmp_path / 'work').iterdir()) == SIZE


@pytest.mark.parametrize(('mode', 'unpacked'), [(0o644, 0o644), (0o755, 0o755), (0o611, 0o644)])
def test_both_unpackers_keep_a_file_executable_by_its_owner_bit(
    tmp_path: Path, mode: int, unpacked: int
) -> None:
    """Harbor's artifact unpack and this one each run standalone from their own source, so they
    share the rule rather than the code: the owner's execute bit, as tarfile's data filter."""
    archive = gzip.compress(_tar(_member('out', kind=tarfile.DIRTYPE), _member('out/f', mode=mode)))
    _unpacked(archive, tmp_path / 'work')
    (tmp_path / 'stage').mkdir()
    artifacts.unpack([('/out', [])], io.BytesIO(archive), tmp_path / 'stage')

    modes = {(tmp_path / root / 'out' / 'f').stat().st_mode & 0o777 for root in ('work', 'stage')}
    assert modes == {unpacked}


def test_a_size_a_header_claims_is_refused_before_its_data_is_read(tmp_path: Path) -> None:
    info, _ = _member('bomb')
    info.size = 1 << 40  # a terabyte claimed, none of it there
    with pytest.raises(LimitError):
        _unpacked(gzip.compress(info.tobuf(tarfile.PAX_FORMAT)), tmp_path / 'work')


@pytest.mark.parametrize(
    'headers',
    [
        _tar(_member('a.txt', pax_headers={'comment': 'x' * workdir_unpack.META_MAX})),
        tarfile.TarInfo('x' * workdir_unpack.META_MAX).tobuf(tarfile.GNU_FORMAT) + bytes(1024),
    ],
    ids=['pax', 'gnu long name'],
)
def test_a_header_bomb_is_refused_before_it_is_read(tmp_path: Path, headers: bytes) -> None:
    with pytest.raises(LimitError, match='bytes of headers'):
        _unpacked(gzip.compress(headers), tmp_path / 'work')


def _escape(target: Path) -> list:
    """A link out of the work directory, then a file written through it."""
    outside = target.parent / 'outside'
    outside.mkdir()
    return [_member('link', kind=tarfile.SYMTYPE, linkname=str(outside)),
            _member('link/escaped.txt', b'pwned')]  # fmt: skip


@pytest.mark.parametrize(
    'members',
    [
        _escape,
        lambda target: [_member('../escaped.txt', b'pwned')],
        lambda target: [_member(str(target.parent / 'outside' / 'escaped.txt'), b'pwned')],
        lambda target: [NOTES, _member('hard', kind=tarfile.LNKTYPE, linkname='notes.txt')],
        lambda target: [_member('dev', kind=tarfile.CHRTYPE)],
        lambda target: [_member('fifo', kind=tarfile.FIFOTYPE)],
    ],
    ids=['symlink out', 'dot dot', 'absolute', 'hard link', 'device', 'fifo'],
)
def test_a_link_a_device_or_a_path_out_is_refused(tmp_path: Path, members: object) -> None:
    target = tmp_path / 'work'
    archive = gzip.compress(_tar(*members(target)))
    with pytest.raises(ValueError, match='a link or a special file|out of the work directory'):
        _unpacked(archive, target)
    assert not list(tmp_path.rglob('escaped.txt'))


@pytest.mark.parametrize('kind', [tarfile.REGTYPE, tarfile.DIRTYPE], ids=['file', 'folder'])
def test_a_name_longer_than_the_file_system_takes_is_a_limit(tmp_path: Path, kind: bytes) -> None:
    with pytest.raises(LimitError, match='longer path'):  # names stop at 255 bytes there
        _unpacked(gzip.compress(_tar(_member('x' * 300, kind=kind))), tmp_path / 'work')


@pytest.mark.parametrize('kind', [tarfile.REGTYPE, tarfile.DIRTYPE], ids=['file', 'folder'])
def test_a_member_under_a_file_comes_before_its_folder(tmp_path: Path, kind: bytes) -> None:
    archive = gzip.compress(_tar(_member('x', b'1'), _member('x/y', kind=kind)))
    with pytest.raises(LimitError, match='before its folder'):  # 'x' is there, not a folder
        _unpacked(archive, tmp_path / 'work')


@pytest.mark.parametrize(
    ('archive', 'said'),
    [
        # Two gzip members: the first without its end blocks, the second a large tar.
        (gzip.compress(_tar(NOTES, end=False)) + gzip.compress(_tar(_member('big', b'x' * SIZE))),
         'end-of-archive'),
        (gzip.compress(_tar(NOTES)) + gzip.compress(_tar(_member('more', b'x'))), 'gzip member'),
        (gzip.compress(_tar(NOTES) + b'MORE'), 'follows the end of the tar'),
        (gzip.compress(_tar(NOTES)) + b'MORE', 'follows the gzip member'),
        (gzip.compress(_tar(NOTES) + b'\0' * 512 + _tar(_member('hidden', b'x'))),
         'follows the end of the tar'),
        # An invalid header, which ends Python's reading early.
        (gzip.compress(_tar(NOTES, end=False) + b'X' * 512 + bytes(1024)), 'end-of-archive'),
    ],
    ids=['two members', 'a member after', 'tar data after', 'bytes after', 'a tar after',
         'an invalid header'],
)  # fmt: skip
def test_anything_after_the_tar_or_its_gzip_member_is_refused(
    tmp_path: Path, archive: bytes, said: str
) -> None:
    with pytest.raises(ValueError, match=said):
        _unpacked(archive, tmp_path / 'work')


class _Chunks(io.RawIOBase):
    """A stream that hands out its chunks one read each, as a pipe may."""

    def __init__(self, *chunks: bytes) -> None:
        self._chunks = list(chunks)

    def read(self, size: int = -1) -> bytes:
        return self._chunks.pop(0) if self._chunks else b''


def test_bytes_after_the_gzip_member_in_a_later_read_are_refused(tmp_path: Path) -> None:
    (tmp_path / 'work').mkdir()
    with pytest.raises(ValueError, match='follows the gzip member'):
        unpack(_Chunks(gzip.compress(_tar(NOTES)), b'MORE'), tmp_path / 'work', FILES, SIZE)


def test_a_cut_gzip_stream_a_file_twice_or_a_seek_back_is_refused(tmp_path: Path) -> None:
    with pytest.raises(EOFError):
        _unpacked(gzip.compress(_tar(NOTES))[:-8], tmp_path / 'cut')  # its check cut off
    with pytest.raises(FileExistsError):
        _unpacked(gzip.compress(_tar(NOTES, NOTES)), tmp_path / 'twice')
    stream = workdir_unpack.Gunzip(io.BytesIO(gzip.compress(_tar(NOTES))), SIZE)
    stream.read(10)
    with pytest.raises(OSError, match='forward only'):
        stream.seek(0)


@pytest.mark.parametrize(
    ('archive', 'code'),
    [
        (gzip.compress(_tar(NOTES)), 0),
        (gzip.compress(_tar(_member('big', b'x' * (SIZE + 1)))), LIMIT_EXIT),
        (gzip.compress(_tar(_member('../escaped.txt', b'pwned'))), 1),
    ],
    # Named: a gzip header holds the time it was made, so the archives differ between the
    # pytest-xdist workers that collect them a second apart, and so would ids made of them.
    ids=['unpacked', 'past a limit', 'a path out'],
)
def test_the_grader_runs_it_standalone(tmp_path: Path, archive: bytes, code: int) -> None:
    assert run_standalone(archive, tmp_path / 'work', FILES, SIZE)[0] == code
