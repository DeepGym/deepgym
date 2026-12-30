"""List the source files that a task's solution made, or whose content it changed, and what is left
of each without its code.

Runs standalone on a machine of the task's agents, in the work directory and with the standard
library alone (see :mod:`deepgym.qa.early_exit`). Before the solution it prints a line for each
source file, and MARK at the end. After it, with those lines as its input, it prints one: MARK, then
the work directory and what :func:`changed` returns. That is as Python writes it, since a small one,
such as Debian's ``python3-minimal``, has no ``json``.
"""

from __future__ import annotations

import binascii
import os
import re
import stat
import sys
from collections.abc import Container, Iterator

_PYTHON = ('.py',)
_JAVASCRIPT = ('.js', '.jsx', '.mjs', '.cjs')
_TYPESCRIPT = ('.ts', '.tsx', '.mts', '.cts')
_TYPES_ALONE = ('.d.ts', '.d.mts', '.d.cts')
_SOURCE = _PYTHON + _JAVASCRIPT + _TYPESCRIPT
_NO_SOURCE = {'node_modules', 'site-packages', 'dist-packages', 'venv', 'dist', 'coverage'}
"""Folders of what was installed or built. Hidden ones are passed by as well."""

_NAME = r'[A-Za-z_$][\w$]*'
_EXPORT = r'^[ \t]*export\s+'
_COMMENT = re.compile(r'//[^\n]*|/\*.*?\*/|#[^\n]*|"""[^"]*"""', re.DOTALL)
_DECLARED = re.compile(
    rf'{_EXPORT}(?:(?:declare|abstract|async|const(?=\s+enum))\s+)*(?:function\s*\*\s*|'
    rf'(?:function|class|enum|const|let|var|type|interface|namespace)\s+)({_NAME})',
    re.MULTILINE,
)
_IN_BRACKETS = re.compile(
    rf'{_EXPORT}(?:(?:type|const|let|var)\s*)?[{{\[]([^}}\]]*)[}}\]]', re.MULTILINE
)
_DEFAULT = re.compile(rf'{_EXPORT}default\b', re.MULTILINE)
_AS_A_WHOLE = re.compile(rf'{_EXPORT}\*\s*as\s+({_NAME})', re.MULTILINE)
_PASSED_ON = re.compile(
    rf'{_EXPORT}(?:type\s+)?\*\s*from\s*(?:"[^"\n]*"|\'[^\'\n]*\')', re.MULTILINE
)


def sources() -> Iterator[tuple[str, bytes]]:
    """The path of each source file below the work directory, and its content."""
    for folder, folders, names in os.walk('.'):
        folders[:] = [name for name in folders if name[0] != '.' and name not in _NO_SOURCE]
        for name in names:
            path = os.path.join(folder, name)
            # A link is none, as what it leads to can lie elsewhere.
            if name.endswith(_SOURCE) and stat.S_ISREG(os.lstat(path).st_mode):
                try:
                    with open(path, 'rb') as file:
                        content = file.read()
                except OSError:  # One that the agents may not read.
                    content = b''
                yield path[2:], content


def as_line(path: str, content: bytes) -> str:
    """The same line before the solution and after it, for a file that it did not change."""
    return f'{binascii.crc32(content)} {path!a}'


def changed(before: Container[str]) -> list[tuple[str, str | None]]:
    """The path of each source file whose line is not one of those from *before*, with what
    :func:`without_code` leaves of it. That is None for a file in which the solution has no code
    either."""
    found = []
    for path, content in sources():
        if as_line(path, content) not in before:
            source = content.decode('utf-8', 'replace')
            code = _COMMENT.sub('', source).strip()
            found.append((path, without_code(path, source) if code else None))
    return sorted(found)


def without_code(name: str, source: str) -> str:
    """What is left of the file *name* with this *source* when its code is gone. A first line with
    ``#!`` is, as tests that start the file itself need it. So are the names that a JavaScript or
    TypeScript module exports, without a value: an ``import`` of a name that is not there stops the
    tests before they run a line of the file."""
    first = source.splitlines()[:1] if source.startswith('#!') else []
    if name.endswith(_PYTHON + _TYPES_ALONE):
        return ''.join(f'{line}\n' for line in first)
    typed = name.endswith(_TYPESCRIPT)
    lines = [f'{line.strip()};' for line in _PASSED_ON.findall(source)]
    for exported in dict.fromkeys(_exported(source)):
        if exported == 'default':
            lines.append('export default undefined;')
        else:
            lines.append(f'export const {exported}{": any" if typed else ""} = undefined;')
            lines += [f'export type {exported} = any;'] if typed else []
    # Some test runners check the types first, and may not know what ends a process.
    first += ['// @ts-nocheck'] if typed else []
    return ''.join(f'{line}\n' for line in [*first, *lines])


def _exported(source: str) -> Iterator[str]:
    """The names under which a module with this *source* exports something."""
    yield from _DECLARED.findall(source)
    yield from _AS_A_WHOLE.findall(source)
    yield from ('default' for _ in _DEFAULT.findall(source))
    for inside in _IN_BRACKETS.findall(source):
        for item in _COMMENT.sub('', inside).split(','):
            # The last of `added`, `sum as added`, `type Added` and `sum: added`.
            yield from re.findall(_NAME, item)[-1:]


if __name__ == '__main__':
    mark, when = sys.argv[1:]
    if when == 'before':
        print(*(as_line(path, content) for path, content in sources()), mark, sep='\n')
    else:
        lines = {*sys.stdin.read().splitlines()}
        if mark in lines:
            print(f'\n{mark} {ascii((os.getcwd(), changed(lines)))}')
        else:
            print('what was there before the solution is not known')
