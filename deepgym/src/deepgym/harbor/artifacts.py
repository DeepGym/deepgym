"""Transfer declared Harbor outputs between sandboxes. Also runs inside the sandbox."""

from __future__ import annotations

import fnmatch
import json
import shutil
import stat
import sys
import tarfile
from collections.abc import Sequence
from pathlib import Path
from typing import BinaryIO

CONFLICT_EXIT = 65
"""Submitted output conflicts with a verifier directory whose contents must survive."""


class ArtifactConflictError(ValueError):
    """The submission's type conflicts with an image path that must be preserved."""


Selections = Sequence[tuple[str, Sequence[str]]]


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
        if not target.is_relative_to(output_dir):
            raise ValueError('target is outside the output directory')
        if _excluded(target, output_dir, patterns):
            raise ValueError('target is excluded')
        if not target.is_file():
            raise ValueError('target is not a regular file')
    except (OSError, RuntimeError, ValueError) as exc:
        print(f'Skipping declared artifact {str(link)!r}: {exc}', file=sys.stderr)
        return None
    return target


def _pack(
    archive: tarfile.TarFile, path: Path, root: Path, patterns: Sequence[str], seen: set[Path]
) -> None:
    if _excluded(path, root, patterns):
        return
    status = path.lstat()
    info = tarfile.TarInfo(path.relative_to('/').as_posix())
    source = path
    if stat.S_ISLNK(status.st_mode):
        if path != root:
            return
        source = _declared_file_target(path, patterns)
        if source is None:
            return
        status = source.stat()
    if stat.S_ISDIR(status.st_mode):
        if path not in seen:
            info.type, info.mode = tarfile.DIRTYPE, 0o755
            archive.addfile(info)
            seen.add(path)
        for child in sorted(path.iterdir()):
            _pack(archive, child, root, patterns, seen)
    elif stat.S_ISREG(status.st_mode):
        if path not in seen:
            info.mode = 0o755 if status.st_mode & 0o111 else 0o644
            info.size = status.st_size
            with source.open('rb') as content:
                archive.addfile(info, content)
            seen.add(path)
    else:
        raise ValueError(f'artifact is not a regular file or directory: {path}')


def pack(artifacts: Selections, stream: BinaryIO) -> None:
    """Archive source paths as regular files and directories, after the agent has stopped."""
    with tarfile.open(fileobj=stream, mode='w|gz') as archive:
        seen: set[Path] = set()
        for name, patterns in artifacts:
            root = Path(name)
            if not root.is_absolute() or '..' in root.parts:
                raise ValueError(f'artifact path is not canonical: {root}')
            # A declared file may lie under a linked directory. Never open it through that link.
            linked_parent = _linked_parent(root)
            if linked_parent is not None:
                print(
                    f'Skipping declared artifact {str(root)!r}: '
                    f'linked parent {str(linked_parent)!r}',
                    file=sys.stderr,
                )
            elif root.is_symlink() or root.exists():
                _pack(archive, root, root, patterns, seen)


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
                path.is_relative_to(name) and not _excluded(path, Path(name), patterns)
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
        if source.exists():
            _overlay(source, target)
        elif target.is_symlink() or target.is_file():
            target.unlink()
        elif target.is_dir():
            if any(target.iterdir()):
                raise ArtifactConflictError(
                    f'missing artifact overlaps a verifier directory: {target}'
                )
            target.rmdir()


if __name__ == '__main__':
    operation, manifest = sys.argv[1:]
    entries = json.loads(manifest)
    if operation == 'pack':
        pack(entries, sys.stdout.buffer)
    elif operation == 'unpack':
        unpack(entries, sys.stdin.buffer, Path('.'))
    elif operation == 'install':
        try:
            install(entries, Path('.'))
        except ArtifactConflictError as exc:
            print(str(exc), file=sys.stderr)
            sys.exit(CONFLICT_EXIT)
    else:
        raise ValueError(f'unknown artifact operation: {operation}')
