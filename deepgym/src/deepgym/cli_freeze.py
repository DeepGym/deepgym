"""``deepgym freeze``: list the files of a folder, such as a set of environments that goes to a
customer, and say later which of them were changed, added or removed."""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import stat
import sys
from pathlib import Path
from typing import NoReturn

from deepgym.case_text import written_out
from deepgym.error_text import error_text
from deepgym.factory.approval import FROZEN_FILE, folder_argument
from deepgym.file_hashing import changes, file_sha256
from deepgym.file_writing import write_atomically

_LINE = re.compile(r'([0-9a-f]{64}|#)  (?!\./)(.+)')
"""A line of ``shasum -a 256``, so that nobody needs DeepGym to check the list, or one of a link. A
list made with ``find`` has ``./`` before each name, and can hold itself."""

_NOT_IN_A_LINE = re.compile('[\n\ud800-\udfff]')
"""A line break, or what Python puts for a byte that is not UTF-8."""


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('folder', type=Path, help='A folder, such as a set of environments')
    parser.add_argument(
        '--check',
        action='store_true',
        help=f'Compare the folder with its {FROZEN_FILE}: name each file that was changed, added '
        'or removed, and exit 1 if there is one, or 2 if it could not compare them',
    )


def run(args: argparse.Namespace) -> None:
    """Write the list of ``args.folder`` into it, or with ``--check`` compare the two. That exits 1
    only if something differs, and 2 if it could not compare them."""
    folder, held = args.folder, args.folder / FROZEN_FILE
    try:
        if not folder.is_dir():
            raise ValueError(f'{folder} is no folder')
        if not args.check:
            _freeze(folder, held)
        elif _differs(folder, held):
            sys.exit(1)
    except (OSError, ValueError) as exc:
        print(f'Error: {error_text(exc)}', file=sys.stderr)
        sys.exit(2 if args.check else 1)


def _freeze(folder: Path, held: Path) -> None:
    if held.exists():
        raise ValueError(f'{held} is there already. Delete it to freeze the folder as it is now')
    found = _found(folder)
    if not found:
        raise ValueError(f'{folder} has no file to freeze')
    if odd := [name for name in found if _NOT_IN_A_LINE.search(name)]:
        raise ValueError(
            'No line of the list can hold a name with a line break, or one that is not UTF-8: '
            + written_out(odd[0])
        )
    text = ''.join(f'{what}  {name}\n' for name, what in sorted(found.items()))
    write_atomically(held, text, mode=0o644)
    print(f'Listed {_files(found)} of {folder} in {held}')
    print(_fingerprint(text.encode()))
    print(
        'Keep that apart from the folder, or send it by mail: whoever can change the files can '
        'also change the list.'
    )
    print(f'To compare later: deepgym freeze {folder_argument(folder)} --check')


def _differs(folder: Path, held: Path) -> bool:
    """Say how *folder* differs from the list *held*, and whether it does."""
    if not held.exists():
        first = f'deepgym freeze {folder_argument(folder)}'
        raise ValueError(
            f'{folder} has no {FROZEN_FILE} to compare it with. If the folder was frozen, somebody '
            f'has taken the list out. If it never was, {first} writes one'
        )
    data = held.read_bytes()
    then = {}
    for number, line in enumerate(data.decode().removesuffix('\n').split('\n'), 1):
        if not (listed := _LINE.fullmatch(line)):
            raise ValueError(f'Line {number} of {held} is not one that deepgym freeze writes')
        then[listed[2]] = listed[1]
    now = _found(folder)
    found = changes(then, now)
    for kind, names in found.items():
        for name in names:
            print(f'{kind}: {written_out(name)}')
    differs = any(found.values())
    if differs:
        counts = ', '.join(f'{len(names):,} {kind}' for kind, names in found.items() if names)
        print(f'{folder} is not as its list says: {counts}')
    else:
        print(f'{folder} is as its list says: {_files(now)}')
    print(_fingerprint(data))
    if not differs:
        print(
            'Compare that with the fingerprint that you kept or got. If it is another, the list '
            'was changed too, and the folder can be another as well.'
        )
    return differs


def _files(found: dict[str, str]) -> str:
    return f'{len(found):,} file{"" if len(found) == 1 else "s"}'


def _fingerprint(held: bytes) -> str:
    return f'Fingerprint of the list (SHA-256): {hashlib.sha256(held).hexdigest()}'


def _found(folder: Path) -> dict[str, str]:
    """The SHA-256 of each file in *folder*, hidden ones too, by its path there. A link stands with
    where it leads and a ``#``, as ``shasum`` skips such a line and can't hash a link to a folder.
    The list itself and the folder's own .git are left out."""
    found = {}
    for here, folders, files in os.walk(folder, onerror=_unreadable):
        if Path(here) == folder:
            folders[:] = [name for name in folders if name != '.git']
            files = [name for name in files if name not in ('.git', FROZEN_FILE)]
        for path in (Path(here, name) for name in [*folders, *files]):
            name = path.relative_to(folder).as_posix()
            mode = path.lstat().st_mode  # is_file() says no to a file that can't be reached
            if stat.S_ISLNK(mode):
                found[f'{name} -> {os.readlink(path)}'] = '#'
            elif stat.S_ISREG(mode):
                found[name] = file_sha256(path)
    return found


def _unreadable(exc: OSError) -> NoReturn:
    raise exc
