"""Unpack a work directory's archive in a grader, within limits: what a Windows session's
capture is restored with (see ``SandboxBackend.restore_workdir``). Also runs inside the
sandbox, standalone, as the agent user: ``python3 -I -S -c <this file> FILES BYTES TARGET``
with the archive on stdin, exiting ``LIMIT_EXIT`` past a limit, ``SETUP_EXIT`` if this Python's
tarfile doesn't apply the header checks, and 1 on any other failure.

One parser reads the archive, so nothing checks one archive and unpacks another: Python's
own gzip and tar readers, here. Only its first gzip member is read, and the tar inside it
must end with an end-of-archive block, with nothing after but zeros and nothing after the
member; links, devices and paths out of the target are refused, not unpacked. What would
take memory, disk or folders past the limits is refused as each header is read, before
anything is built from it.
"""

from __future__ import annotations

import errno
import io
import shutil
import sys
import tarfile
import zlib
from pathlib import Path, PurePosixPath
from typing import BinaryIO

LIMIT_EXIT = 3
"""Exit code for an archive past a limit: a bound on the agent's output, not a fault in it."""

SETUP_EXIT = 4
"""Exit code for a Python whose tarfile doesn't apply the header checks, found before the
archive is read: the grader's own failure, not the agent's."""

META_MAX = 256 << 10
"""Most bytes of pax and long-name headers one member may carry, read whole into memory. A
Windows path is at most 32,767 characters, under 100 KiB in UTF-8, and tar.exe writes
little else there."""

_META_TYPES = (
    tarfile.XHDTYPE, tarfile.SOLARIS_XHDTYPE, tarfile.GNUTYPE_LONGNAME, tarfile.GNUTYPE_LONGLINK,
)  # fmt: skip


class LimitError(Exception):
    """Raise when the archive passes a limit."""


class SetupError(Exception):
    """Raise when this Python's tarfile doesn't apply the header checks."""


class Gunzip:
    """The first gzip member of *raw*, decompressed as tarfile reads it, forward only, and
    refused once more than *cap* bytes come out of it."""

    def __init__(self, raw: BinaryIO, cap: int) -> None:
        self.raw, self.cap, self.position = raw, cap, 0
        self.last = b''  # what the last read returned
        self._inflate = zlib.decompressobj(16 + zlib.MAX_WBITS)
        self._pending = b''

    def read(self, size: int) -> bytes:
        while len(self._pending) < size and not self._inflate.eof:
            data = self._inflate.unconsumed_tail or self.raw.read(1 << 16)
            if not data:
                raise EOFError('the gzip stream ends early')
            self._pending += self._inflate.decompress(data, size - len(self._pending))
        self.last, self._pending = self._pending[:size], self._pending[size:]
        self.position += len(self.last)
        if self.position > self.cap:
            raise LimitError(f'it unpacks to over {self.cap} bytes of tar')
        return self.last

    def tell(self) -> int:
        return self.position

    def seek(self, position: int, whence: int = 0) -> int:
        if whence or position < self.position:
            raise OSError('the archive is read forward only')
        while self.position < position:
            if not self.read(min(position - self.position, 1 << 16)):
                raise EOFError('the archive ends early')
        return self.position

    def rest_after_member(self) -> bytes:
        """Return what follows the gzip member, once it has ended."""
        return self._inflate.unused_data or self.raw.read(1)


def _checked_headers() -> type[tarfile.TarInfo]:
    """Return a TarInfo that refuses, as each header is read and before tarfile reads what it
    describes, what would take memory past the limits: a sparse member (its map), a global pax
    header (copied into every member after it), a negative size, and more than ``META_MAX`` of
    pax and long-name headers for one member."""
    meta = 0

    class Checked(tarfile.TarInfo):
        def _proc_member(self, archive: tarfile.TarFile) -> tarfile.TarInfo:
            # tarfile's hook for subclasses, called on each header it parses before anything
            # else; its recent security releases no longer call frombuf, where these were
            nonlocal meta
            if self.type == tarfile.GNUTYPE_SPARSE:
                raise LimitError(f'{self.name!r} is a sparse member')
            if self.type == tarfile.XGLTYPE:
                raise LimitError('it has a global pax header')
            if self.size < 0:
                raise LimitError(f'{self.name!r} has a negative size')
            meta = meta + self.size if self.type in _META_TYPES else 0
            if meta > META_MAX:
                raise LimitError(f'a member has over {META_MAX} bytes of headers')
            return super()._proc_member(archive)

        def _proc_gnusparse_10(self, *args: object) -> None:  # each builds a pax sparse map
            raise LimitError('it has a sparse member')

        _proc_gnusparse_00 = _proc_gnusparse_01 = _proc_gnusparse_10

    return Checked


def _check_this_python() -> None:
    """Make sure this Python's tarfile applies ``_checked_headers``' refusals, which it reaches
    through private methods that security releases have changed: a global pax header and a
    pax sparse map (as large as an archive says) must each be refused, in archives that tarfile
    reads without error otherwise.

    Raises:
        SetupError: If either is not refused by these checks: it gets through, or tarfile
            fails on it in a way of its own, which is not how the checks were tested.
    """
    for archive_headers, member_headers in (
        ({'k': 'v'}, {}),  # a global pax header
        ({}, {'GNU.sparse.major': '1', 'GNU.sparse.minor': '0'}),  # a sparse map, of no pairs
    ):
        try:
            probe = io.BytesIO()
            with tarfile.open(fileobj=probe, mode='w', pax_headers=archive_headers) as archive:
                member = tarfile.TarInfo('probe')
                member.size, member.pax_headers = 2, member_headers
                archive.addfile(member, io.BytesIO(b'0\n'))
            probe.seek(0)
            tarfile.open(fileobj=probe, mode='r:', tarinfo=_checked_headers()).close()
        except LimitError:
            continue
        except Exception as exc:
            raise SetupError(f"this Python's tarfile fails the checks' probe: {exc}") from exc
        raise SetupError("this Python's tarfile doesn't apply the header checks")


def unpack(raw: BinaryIO, target: Path, files: int, size: int) -> None:
    """Unpack the gzipped tar *raw* into the existing directory *target*.

    Raises:
        LimitError: If it holds more than *files* members, folders included, or *size* bytes
            in its files, its tar is over twice *size*, a member's folder isn't an earlier
            member (tar.exe lists a folder before what is in it), a path is longer than this
            file system takes, or a header is refused (see ``_checked_headers``).
        SetupError: If this Python's tarfile doesn't apply the header checks, found before
            *raw* is read.
        ValueError: If a member is a link, a device or a path out of *target*, or anything
            follows the tar or its gzip member.
    """
    _check_this_python()
    stream = Gunzip(raw, 2 * size)
    count = total = 0
    with tarfile.open(fileobj=stream, mode='r:', tarinfo=_checked_headers()) as archive:
        while (member := archive.next()) is not None:
            archive.members.clear()  # tarfile keeps every member it reads: keep none
            if member.size < 0:  # given in a pax header, after its member's own was read
                raise LimitError(f'{member.name!r} has a negative size')
            count, total = count + 1, total + member.size
            if count > files or total > size:
                raise LimitError(f'it unpacks to over {files} files or {size} bytes')
            relative = PurePosixPath(member.name)
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError(f'{member.name!r} is a path out of the work directory')
            path = target.joinpath(*relative.parts)
            try:
                # Only this unpack makes folders in the empty target, never a link, so a folder
                # there is a member listed earlier: memory holds no record of them.
                if not path.parent.is_dir():
                    raise LimitError(f'{member.name!r} comes before its folder')
                if member.isdir():
                    path.mkdir(exist_ok=True)
                elif member.isreg():
                    with archive.extractfile(member) as content, path.open('xb') as output:
                        shutil.copyfileobj(content, output)
                    path.chmod(0o755 if member.mode & 0o100 else 0o644)
                else:
                    raise ValueError(f'{member.name!r} is a link or a special file')
            except OSError as exc:
                if exc.errno != errno.ENAMETOOLONG:
                    raise
                raise LimitError(f'{member.name!r} is a longer path than the grader takes') from exc
        end = archive.offset
    if stream.position != end + tarfile.BLOCKSIZE or stream.last.strip(b'\0'):
        raise ValueError('the tar does not end with an end-of-archive block')
    while chunk := stream.read(1 << 16):
        if chunk.strip(b'\0'):
            raise ValueError('data follows the end of the tar')
    if stream.rest_after_member():
        raise ValueError('data follows the gzip member')


if __name__ == '__main__':
    files, size, target = sys.argv[1:]
    try:
        unpack(sys.stdin.buffer, Path(target), int(files), int(size))
    except LimitError as exc:
        print(exc)
        sys.exit(LIMIT_EXIT)
    except SetupError as exc:
        print(exc)
        sys.exit(SETUP_EXIT)
