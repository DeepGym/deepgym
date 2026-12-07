"""Archives built to take the grader's memory, disk or folders past the unpack's limits
(deepgym.workdir_unpack): each is refused quickly, at the header that would, as a limit (so
the capture is a truncated 0), and the process unpacking it stays small."""

import gzip
import io
import tarfile
import time
import zlib
from collections.abc import Callable
from pathlib import Path

import pytest

from deepgym import workdir_unpack
from deepgym.workdir_unpack import LIMIT_EXIT, SETUP_EXIT, LimitError, unpack
from tests.test_workdir_unpack import _member, _tar, run_standalone

FILES, SIZE = 100_000, 1 << 30  # what the Windows grader unpacks within
PEAK_MIB = 64  # these took 169 to 518 MiB before they were refused as each header is read


def _octal(value: int, digits: int) -> bytes:
    return b'%0*o\0' % (digits - 1, value)


def _old_gnu_sparse(name: bytes, blocks: int, realsize: int) -> bytes:
    """An old GNU sparse member ('S'): *blocks* extension blocks of 21 (offset, size) pairs
    each, then 512 stored bytes that unpack to *realsize*."""
    header = bytearray(512)
    header[0 : len(name)] = name
    for start, value, digits in (
        (100, 0o644, 8),
        (108, 0, 8),
        (116, 0, 8),
        (124, 512, 12),
        (136, 0, 12),
        (386, 0, 12),
        (398, 512, 12),
        (483, realsize, 12),
    ):
        header[start : start + digits] = _octal(value, digits)
    header[156:157], header[257:265], header[482] = b'S', b'ustar  \0', 1 if blocks else 0
    header[148:156] = b' ' * 8
    header[148:156] = b'%06o\0 ' % sum(header)
    extension = bytearray(_octal(1, 12) * 42 + bytes(8))
    extension[504] = 1
    chain = bytes(extension) * (blocks - 1) + bytes(extension[:504]) + bytes(8) if blocks else b''
    return bytes(header) + chain + b'\1' * 512  # fmt: skip


def _negative_folders_then_sparse_files() -> bytes:
    """Eight times: a folder whose pax header gives back 1 MiB of the budget, then an old
    sparse file that unpacks to 1 MiB from 512 bytes (8 MiB written in a 1 MiB budget)."""
    parts = []
    for n in range(8):
        folder, _ = _member(f'd{n}', kind=tarfile.DIRTYPE, pax_headers={'size': str(-(1 << 20))})
        parts += [_tar((folder, b''), end=False), _old_gnu_sparse(b's%d.bin' % n, 0, 1 << 20)]
    return b''.join(parts) + bytes(1024)


def _sparse_10_map(pairs: int) -> bytes:
    """A pax GNU sparse 1.0 member whose map, read from its data, claims *pairs* pairs."""
    body = b'%d\n' % pairs + b'1\n' * (2 * pairs)
    body += bytes(-len(body) % 512)
    sparse = {'GNU.sparse.major': '1', 'GNU.sparse.minor': '0', 'GNU.sparse.name': 's.bin',
              'GNU.sparse.realsize': '1'}  # fmt: skip
    return _tar(_member('s', body, pax_headers=sparse))


def _global_header(keys: int, files: int) -> bytes:
    """A global pax header of *keys* keys, which tarfile copies into each of *files* files."""
    headers = {f'k{n:05d}': 'v' for n in range(keys)}
    global_header = tarfile.TarInfo.create_pax_global_header(headers)
    return global_header + _tar(*(_member(f'f{n}') for n in range(files)))


ATTACKS: dict[str, tuple[Callable[[], bytes], int]] = {
    'negative folder sizes, then sparse files': (_negative_folders_then_sparse_files, 1 << 20),
    'a sparse map of 20,000 blocks': (lambda: _old_gnu_sparse(b's', 20_000, 1024) + bytes(1024),
                                      SIZE),
    'a sparse 1.0 map of a million pairs': (lambda: _sparse_10_map(1_000_000), SIZE),
    'a global header of 30,000 keys over 200 files': (lambda: _global_header(30_000, 200), SIZE),
    'files 400 folders deep, none listed': (
        lambda: _tar(*(_member(f'm{n}/' + 'a/' * 399 + 'f') for n in range(20))), SIZE),
}  # fmt: skip


@pytest.mark.parametrize('attack', list(ATTACKS))
def test_an_attack_is_refused_quickly_and_small_as_a_limit(tmp_path: Path, attack: str) -> None:
    build, size = ATTACKS[attack]
    archive = gzip.compress(build(), compresslevel=1)
    started = time.monotonic()
    code, peak = run_standalone(archive, tmp_path / 'work', FILES, size)

    assert (code, time.monotonic() - started < 20) == (LIMIT_EXIT, True)
    assert peak < PEAK_MIB, f'{peak} MiB'
    assert sum(path.stat().st_size for path in (tmp_path / 'work').rglob('*')) <= size


def test_zeros_after_the_tar_are_inflated_a_piece_at_a_time(tmp_path: Path) -> None:
    """Zeros after the end block are allowed (a record's padding), but each read inflates only
    what it asks for: 64 KiB of input can hold 64 MiB of zeros."""
    deflate, block = zlib.compressobj(9, zlib.DEFLATED, 31), bytes(1 << 20)
    archive = deflate.compress(_tar(_member('a.txt', b'x')))
    archive += b''.join(deflate.compress(block) for _ in range(128)) + deflate.flush()
    code, peak = run_standalone(archive, tmp_path / 'work', FILES, SIZE)

    assert (code, peak < PEAK_MIB) == (0, True), f'{peak} MiB'


def _header(info: tarfile.TarInfo, size: bytes) -> bytes:
    """*info*'s 512-byte ustar header with its size field set to *size*, checksum redone."""
    header = bytearray(info.tobuf(tarfile.GNU_FORMAT)[:512])
    header[124:136] = size
    header[148:156] = b' ' * 8
    header[148:156] = b'%06o\0 ' % sum(header)
    return bytes(header)


def test_a_header_with_a_negative_size_is_refused_as_it_is_read(tmp_path: Path) -> None:
    longname, _ = _member('././@LongLink', kind=tarfile.GNUTYPE_LONGNAME)
    archive = _header(longname, b'\xff' * 12) + _tar(_member('a.txt'))  # -1, in base 256
    (tmp_path / 'work').mkdir()
    with pytest.raises(LimitError, match='negative size'):
        unpack(io.BytesIO(gzip.compress(archive)), tmp_path / 'work', FILES, SIZE)


def test_headers_for_one_member_are_bounded_together(tmp_path: Path) -> None:
    half = 'x' * (workdir_unpack.META_MAX // 2 + 1)
    first, second = (_member(name, pax_headers={'comment': half})[0] for name in 'ab')
    archive = first.tobuf(tarfile.PAX_FORMAT)[:-512] + _tar((second, b''))  # two pax headers
    (tmp_path / 'work').mkdir()
    with pytest.raises(LimitError, match='bytes of headers'):
        unpack(io.BytesIO(gzip.compress(archive)), tmp_path / 'work', FILES, SIZE)


@pytest.mark.parametrize(
    'sparse',
    [
        {'GNU.sparse.size': '1000', 'GNU.sparse.numblocks': '1', 'GNU.sparse.offset': '0',
         'GNU.sparse.numbytes': '10'},  # format 0.0
        {'GNU.sparse.map': '0,10', 'GNU.sparse.realsize': '1000'},  # 0.1
        {'GNU.sparse.major': '1', 'GNU.sparse.minor': '0', 'GNU.sparse.realsize': '1000'},  # 1.0
    ],
    ids=['0.0', '0.1', '1.0'],
)  # fmt: skip
def test_a_sparse_member_in_any_pax_format_is_refused(tmp_path: Path, sparse: dict) -> None:
    archive = _tar(_member('s', b'1\n0\n10\n'.ljust(512, b'\0') + b'x' * 10, pax_headers=sparse))
    (tmp_path / 'work').mkdir()
    with pytest.raises(LimitError, match='sparse'):
        unpack(io.BytesIO(gzip.compress(archive)), tmp_path / 'work', FILES, SIZE)


def test_a_negative_size_from_a_pax_header_is_refused(tmp_path: Path) -> None:
    """On a folder, which tarfile doesn't skip by its size (recent releases refuse a file's
    negative size themselves): it would give back a MiB of the budget."""
    folder = _member('d', kind=tarfile.DIRTYPE, pax_headers={'size': '-1048576'})
    archive = _tar(folder, _member('g', b'x' * 2048))
    (tmp_path / 'work').mkdir()
    with pytest.raises(LimitError, match='negative size'):
        unpack(io.BytesIO(gzip.compress(archive)), tmp_path / 'work', FILES, 1024)


def test_folders_deep_and_many_keep_no_paths_in_memory(tmp_path: Path) -> None:
    """A chain of 400 folders, then 30,000 beside its deepest: unpacked, and no folder's path
    is kept in memory (a set of them took over 100 MiB)."""
    chain = ['/'.join(['a'] * depth) for depth in range(1, 401)]
    folders = [*chain, *(f'{chain[-1]}/s{n}' for n in range(30_000))]
    archive = _tar(*(_member(folder, kind=tarfile.DIRTYPE) for folder in folders))
    code, peak = run_standalone(
        gzip.compress(archive, compresslevel=1), tmp_path / 'work', FILES, SIZE
    )

    assert (code, peak < PEAK_MIB) == (0, True), f'{peak} MiB'


def test_headers_are_bounded_per_member_and_members_are_not_kept(tmp_path: Path) -> None:
    """300 files, each with 250 KiB of pax header: within the bound one by one, and not kept,
    so the unpack stays small though they add up to 75 MiB."""
    comment = 'x' * (250 << 10)
    archive = _tar(*(_member(f'f{n}', pax_headers={'comment': comment}) for n in range(300)))
    code, peak = run_standalone(gzip.compress(archive), tmp_path / 'work', FILES, SIZE)

    assert (code, len(list((tmp_path / 'work').iterdir()))) == (0, 300)
    assert peak < PEAK_MIB, f'{peak} MiB'


UNTESTED_TARFILES = {  # run before the unpacker: a tarfile that skips a hook or errors its own way
    'headers dispatched without the hook': (
        'import tarfile\n'
        'init = tarfile.TarFile.__init__\n'
        'def __init__(self, *args, tarinfo=None, **kwargs):\n'
        '    skips = {"_proc_member": tarfile.TarInfo._proc_member}\n'
        '    init(self, *args, tarinfo=tarinfo and type("Skips", (tarinfo,), skips), **kwargs)\n'
        'tarfile.TarFile.__init__ = __init__\n'
    ),
    'sparse maps built elsewhere': (
        'import tarfile\n'
        'pax = tarfile.TarInfo._proc_pax\n'
        'def _proc_pax(self, tar):\n'
        '    self._proc_gnusparse_10 = lambda *args: None\n'
        '    return pax(self, tar)\n'
        'tarfile.TarInfo._proc_pax = _proc_pax\n'
    ),
    'a global pax header refused by tarfile itself': (  # as releases now refuse negative sizes
        'import tarfile\n'
        "name = '_frombuf' if hasattr(tarfile.TarInfo, '_frombuf') else 'frombuf'\n"
        'parse = getattr(tarfile.TarInfo, name).__func__\n'
        'def refusing(cls, buf, *args, **kwargs):\n'
        '    info = parse(cls, buf, *args, **kwargs)\n'
        '    if info.type == tarfile.XGLTYPE:\n'
        "        raise tarfile.ReadError('global pax headers are not supported')\n"
        '    return info\n'
        'setattr(tarfile.TarInfo, name, classmethod(refusing))\n'
    ),
    'a pax sparse map refused by tarfile itself': (
        'import tarfile\n'
        'pax = tarfile.TarInfo._proc_pax\n'
        'def _proc_pax(self, tar):\n'
        '    start = tar.fileobj.tell()\n'
        '    records = tar.fileobj.read(self._block(self.size))\n'
        '    tar.fileobj.seek(start)\n'
        "    if b'GNU.sparse.major' in records:\n"
        "        raise tarfile.ReadError('this sparse map is not supported')\n"
        '    return pax(self, tar)\n'
        'tarfile.TarInfo._proc_pax = _proc_pax\n'
    ),
    'a probe tarfile refuses to write': (  # the probes are built inside the check too
        'import tarfile\n'
        'def refusing(*args, **kwargs):\n'
        "    raise ValueError('this tarfile writes no global pax headers')\n"
        'tarfile.TarInfo.create_pax_global_header = classmethod(refusing)\n'
    ),
}


@pytest.mark.parametrize('python', list(UNTESTED_TARFILES))
def test_a_tarfile_the_checks_were_not_tested_on_is_refused_before_the_archive_is_read(
    tmp_path: Path, python: str
) -> None:
    archive = gzip.compress(_tar(_member('a.txt', b'x')))  # no pax header: never probed
    work = tmp_path / 'work'
    code, _ = run_standalone(archive, work, FILES, SIZE, prelude=UNTESTED_TARFILES[python])

    assert (code, list(work.iterdir())) == (SETUP_EXIT, [])
