"""Leave out of an answer's patch what a build, an install or a test run left behind.

A patch runner begins with this source, since it runs in a task's image, without DeepGym and on a
Python that can be as old as 3.8.
"""

from __future__ import annotations

import posixpath
import re

# 'testing' is left out: it is as often a shipped package (django.test, @proton/testing) as a test
# directory.
_TEST_DIRS = {
    'test', 'tests', '__tests__', 'testdata', 'spec', 'specs', '__snapshots__', '__mocks__',
}  # fmt: skip
# Compiled code: no part of an answer in a test directory. Elsewhere a fix may bring some.
_COMPILED_EXTS = {
    '.a', '.class', '.dll', '.jar', '.node', '.o', '.phar', '.so', '.syso', '.wasm',
}  # fmt: skip
_LEFT_OUT: list[str] = []
"""The files that :func:`_leave_out` took out of a patch."""


def _components(rel: str) -> list[str]:
    """Lowercased path components, without '' and '.' (git -z paths are raw, normalized)."""
    return [part for part in rel.lower().split('/') if part not in ('', '.')]


def _is_compiled(rel: str) -> bool:
    """Whether *rel* is what Python compiled, or other compiled code in a test directory."""
    *dirs, name = _components(rel) or ['']
    ext = posixpath.splitext(name)[1]
    in_tests = any(part in _TEST_DIRS for part in dirs)
    return '__pycache__' in dirs or ext in ('.pyc', '.pyo') or (in_tests and ext in _COMPILED_EXTS)


def _is_installed(rel: str) -> bool:
    """Whether *rel* is what `npm install` or `pip install -e .` made."""
    return any(part == 'node_modules' or part.endswith('.egg-info') for part in _components(rel))


def _is_leftover(rel: str) -> bool:
    """Whether *rel* is a compiled or an installed file."""
    return _is_compiled(rel) or _is_installed(rel)


def _leave_out_first(texts: list[str], line: str) -> None:
    """Take the first of *texts* out if it is of a compiled or an installed file: of the one that
    git names in *line*, or of another that `diff -u` wrote. :data:`_LEFT_OUT` names that too."""
    names = re.match(r'--- ([^\t\r\n]*).*\n[+]{3} ([^\t\r\n]*)', texts[0]).groups()
    names = [name for name in names if name != '/dev/null']
    if any(_is_leftover(name.strip('"')) for name in names):
        del texts[0]
        if f' {names[-1]} ' not in f'{line} ':
            _LEFT_OUT.append(re.sub('^"?([a-z]/)?', '', names[-1]).rstrip('"'))


def _leave_out(patch: str, all_binary: bool) -> str:
    """*patch* without compiled and installed files, and without binary ones of which git wrote only
    that they differ, as it can't apply those. With *all_binary* no binary file stays, as in
    SWE-bench Pro's own evaluation. :data:`_LEFT_OUT` names what is gone."""
    kept = []
    for section in re.split('(?=^diff --git )', patch, flags=re.MULTILINE):
        # `diff --git a/old b/new`, of which git quotes a name with special characters.
        line = section.partition('\n')[0]
        names = [name.rstrip('"') for name in re.split(' "?[a-z]/', line)]
        # Files can follow without a line of git's, as `diff -u` writes them.
        head, *texts = re.split(r'\n(?=--- .*\n[+]{3} .*\n@@ -)', section)
        binary = re.search('^(Binary files .* differ|GIT binary patch)$', head, re.MULTILINE)
        # git can delete a file by its full id alone.
        deletes = re.search(r'^index [0-9a-f]{40,}\.\.0{40,}$', section, re.MULTILINE)
        applies = not binary or binary[1] == 'GIT binary patch' or deletes
        if section.startswith('diff --git ') and (
            any(map(_is_leftover, names)) or not applies or (binary and all_binary)
        ):
            _LEFT_OUT.append(names[-1])
            if texts and not binary:
                _leave_out_first(texts, line.rstrip('\r'))
            kept.extend('\n' + text for text in texts)
        else:
            kept.append(section)
    return ''.join(kept)


def _left_out_note() -> str:
    """The line for a result's details that names what :func:`_leave_out` took out, if anything."""
    if not _LEFT_OUT:
        return ''
    named = ', '.join(name.strip()[-4096:] for name in _LEFT_OUT[:5])  # Linux has no longer path
    more = f' and {len(_LEFT_OUT) - 5} more' if len(_LEFT_OUT) > 5 else ''
    return f'\nLeft out of the patch, as binary, compiled or installed: {named}{more}'
