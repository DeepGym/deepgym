"""Transfer declared Harbor outputs between sandboxes. Also runs inside the sandbox."""

from __future__ import annotations

import fnmatch
import json
import shutil
import stat
import sys
import tarfile
import zlib  # noqa: F401 - tarfile asks for it later, when it is too late to say what is missing
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO

CONFLICT_EXIT = 65
"""Submitted output conflicts with a verifier directory whose contents must survive."""


class ArtifactConflictError(ValueError):
    """The submission's type conflicts with an image path that must be preserved."""


if TYPE_CHECKING:  # Python before 3.9 can't make this type.
    Selections = Sequence[tuple[str, Sequence[str]]]


def _is_within(path: Path, folder: Path) -> bool:
    """``Path.is_relative_to``, which Python has since 3.9."""
    return folder == path or folder in path.parents


def _excluded(path: Path, root: Path, patterns: Sequence[str]) -> bool:
    parts = (root.name, *path.relative_to(root).parts)
    return any(
        fnmatch.fnmatchcase('/'.join(parts[i:end]), pattern)
        for pattern in patterns
        for i in range(len(parts))
        for end in range(i + 1, len(parts) + 1)
    )


def _linked_parent(path: Path) -> Path | None:
    return next((parent for parent in reversed(path.parents) if parent.is_symlink()), None)


def _declared_file_target(link: Path, patterns: Sequence[str]) -> Path | None:
    """An explicit link may provide one regular file from the same output directory."""
    output_dir = link.parent
    try:
        if output_dir == Path('/'):
            raise ValueError('no containing output directory')
        target = link.resolve(strict=True)
        if not _is_within(target, output_dir):
            raise ValueError('target is outside the output directory')
        if _excluded(target, output_dir, patterns):
            raise ValueError('target is excluded')
        if not target.is_file():
            raise ValueError('target is not a regular file')
    except (OSError, RuntimeError, ValueError) as exc:
        _say(link, f'not handed over, {exc}')
        return None
    return target


def _say(path: Path, what: str) -> None:
    """Tell the run what the agent left of *path*: it keeps what the packer prints on stderr. The
    archive can still be too large for the tests to get it."""
    print(f'Left by the agent: {str(path)!r}: {what}', file=sys.stderr)


def _count(number: int, thing: str) -> str:
    return f'{number} {thing}' if number == 1 else f'{number} {thing}s'


class _Packed:
    """What an archive holds, each path once: a file with its bytes, a folder with None. And what
    stays out of it below a declared folder, with the kind of thing that it is. The paths *apart*
    go over by themselves."""

    def __init__(self, apart: Sequence[str]) -> None:
        self.apart = {Path(path) for path in apart}
        self.paths: dict[Path, int | None] = {}
        self.left_out: dict[Path, str] = {}

    def describe(self, root: Path) -> str:
        """What *root* holds of it, and what of *root* stays out."""
        below = [size for path, size in self.paths.items() if _is_within(path, root)]
        sizes = [size for size in below if size is not None]
        said = f'{_count(len(sizes), "file")}, {_count(sum(sizes), "byte")}'
        if any(_is_within(path, root) for path in self.apart):
            said += ' beside what the task declares there'
        kinds: dict[str, list[Path]] = {}
        for path, kind in self.left_out.items():
            if _is_within(path, root):
                kinds.setdefault(kind, []).append(path)
        for kind, paths in kinds.items():
            which = 'the first ' if len(paths) > 1 else ''
            said += f'; {_count(len(paths), kind)} not handed over, {which}{str(paths[0])!r}'
        return said


def _pack(
    archive: tarfile.TarFile, path: Path, root: Path, patterns: Sequence[str], packed: _Packed
) -> None:
    if path in packed.apart:
        return
    if _excluded(path, root, patterns):
        packed.left_out[path] = 'excluded path'  # by the task, though the agent left it
        return
    status = path.lstat()
    info = tarfile.TarInfo(path.relative_to('/').as_posix())
    source = path
    if stat.S_ISLNK(status.st_mode):
        if path != root:
            packed.left_out[path] = 'link'
            return
        source = _declared_file_target(path, patterns)
        if source is None:
            return
        status = source.stat()
    if stat.S_ISDIR(status.st_mode):
        if path not in packed.paths:
            info.type, info.mode = tarfile.DIRTYPE, 0o755
            archive.addfile(info)
            packed.paths[path] = None
        for child in sorted(path.iterdir()):
            try:
                _pack(archive, child, root, patterns, packed)
            except PermissionError:  # root's own file, say
                packed.left_out[child] = 'unreadable path'
    elif stat.S_ISREG(status.st_mode):
        if path not in packed.paths:
            info.mode = 0o755 if status.st_mode & 0o111 else 0o644
            info.size = status.st_size
            with source.open('rb') as content:
                archive.addfile(info, content)
            packed.paths[path] = status.st_size
    elif path != root:
        packed.left_out[path] = 'special file'  # a socket that a server left there, say
    else:
        raise ValueError(f'artifact is not a regular file or directory: {path}')


def pack(artifacts: Selections, stream: BinaryIO, apart: Sequence[str] = ()) -> None:
    """Archive source paths as regular files and directories, after the agent has stopped, and
    say what there is of each. The paths *apart* go over by themselves, with their own patterns."""
    with tarfile.open(fileobj=stream, mode='w|gz') as archive:
        packed = _Packed(apart)
        for name, patterns in artifacts:
            root = Path(name)
            if not root.is_absolute() or '..' in root.parts:
                raise ValueError(f'artifact path is not canonical: {root}')
            # A declared file may lie under a linked directory. Never open it through that link.
            linked_parent = _linked_parent(root)
            if linked_parent is not None:
                _say(root, f'not handed over, linked parent {str(linked_parent)!r}')
            elif root.is_symlink() or root.exists():
                _pack(archive, root, root, patterns, packed)
                if root in packed.paths:
                    _say(root, packed.describe(root))
            else:
                _say(root, 'not there')


def free(artifacts: Selections) -> list[str]:
    """The places where a clean image has nothing, or an empty folder. Root may put an output
    there, as it touches nothing of the image's. A place behind a link is never one."""

    def is_free(place: Path) -> bool:
        if place.is_symlink() or _linked_parent(place) is not None:
            return False
        return not place.exists() or (place.is_dir() and not any(place.iterdir()))

    return [name for name, _ in artifacts if is_free(Path(name))]


def unpack(artifacts: Selections, stream: BinaryIO, stage: Path) -> None:
    """Unpack the transfer as the solver in an empty private stage, checking every member."""
    with tarfile.open(fileobj=stream, mode='r|gz') as archive:
        for item in archive:
            rel = Path(item.name)
            if (
                rel.is_absolute()
                or '..' in rel.parts
                or not rel.parts
                or rel.as_posix() != item.name
            ):
                raise ValueError(f'invalid artifact archive path: {item.name}')
            path = Path('/') / rel
            if not any(
                _is_within(path, Path(name)) and not _excluded(path, Path(name), patterns)
                for name, patterns in artifacts
            ):
                raise ValueError(f'undeclared artifact member: {path}')
            target = stage / rel
            if item.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif item.isreg():
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(item) as content, target.open('xb') as output:
                    shutil.copyfileobj(content, output)
                target.chmod(0o755 if item.mode & 0o100 else 0o644)  # as tarfile.data_filter
            else:
                raise ValueError(f'invalid artifact member type: {path}')


def _overlay(source: Path, target: Path) -> None:
    if source.is_dir():
        if target.is_symlink() or (target.exists() and not target.is_dir()):
            target.unlink()
        target.mkdir(parents=True, exist_ok=True)
        for child in source.iterdir():
            _overlay(child, target / child.name)
    else:
        if not target.is_symlink() and target.is_dir():
            if any(target.iterdir()):
                raise ArtifactConflictError(
                    f'submitted file would replace a verifier directory: {target}'
                )
            target.rmdir()
        if target.is_symlink() or (target.exists() and not target.is_dir()):
            # Replacing a name does not overwrite another file linked to the old inode.
            target.unlink()
        target.parent.mkdir(parents=True, exist_ok=True)
        with source.open('rb') as data, target.open('xb') as output:
            shutil.copyfileobj(data, output)
        target.chmod(source.stat().st_mode & 0o755)


def install(artifacts: Selections, stage: Path) -> None:
    """Overlay only declared outputs. Preserve verifier-only files inside directory artifacts."""
    for name, patterns in artifacts:
        target = Path(name)
        if not target.is_absolute() or '..' in target.parts:
            raise ValueError(f'verifier artifact path is not canonical: {target}')
        if _excluded(target, target, patterns):
            continue
        source = stage / target.relative_to('/')
        if _linked_parent(target) is not None:
            if source.exists():
                raise ValueError(f'verifier artifact parent is linked: {target}')
            continue
        try:
            _install(source, target)
        except PermissionError as exc:
            raise ValueError(
                f"{exc}. The tests' image has files of its own at {name}, so declare a file that "
                'it does not have, or a place in the work directory or in /logs/artifacts'
            ) from exc


def _install(source: Path, target: Path) -> None:
    if source.exists():
        _overlay(source, target)
    elif target.is_symlink() or target.is_file():
        target.unlink()
    elif target.is_dir():
        if any(target.iterdir()):
            raise ArtifactConflictError(f'missing artifact overlaps a verifier directory: {target}')
        target.rmdir()


if __name__ == '__main__':
    operation, manifest, *apart = sys.argv[1:]
    entries = json.loads(manifest)
    try:
        if operation == 'pack':
            pack(entries, sys.stdout.buffer, apart)
        elif operation == 'free':
            print(json.dumps(free(entries)))
        elif operation == 'unpack':
            unpack(entries, sys.stdin.buffer, Path('.'))
        elif operation == 'install':
            install(entries, Path('.'))
        else:
            raise ValueError(f'unknown artifact operation: {operation}')
    except ArtifactConflictError as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(CONFLICT_EXIT)
    except (OSError, ValueError) as exc:  # In one line, as the run shows it to a person.
        sys.exit(str(exc))
