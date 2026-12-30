"""A leftover's own text goes with it, and what follows stays: `diff -u` writes no line like git's
in front of a file, so a text of it can stand right behind a leftover.
"""

from collections.abc import Callable
from pathlib import Path

import pytest

from tests.test_patch_leftovers import (  # noqa: F401
    _LEFT_OUT,
    _fix,
    _Task,
    _write,
    either_task,
)
from tests.test_patch_tampering import _CALC, _FIX

_COPIES = ('-C', '--find-copies-harder')


def _move_out(repo: Path) -> None:
    (repo / 'calc.pyc').unlink()
    (repo / 'notes.txt').write_bytes(b'text\n' * 9 + b'more\n')


@pytest.mark.parametrize('line', ['', 'diff -ru a/calc.py b/calc.py\n'], ids=['u', 'ru'])
@pytest.mark.parametrize(
    ('edit', 'name', 'flags'),
    [
        (_write('a b.pyc'), 'a b.pyc', ()),
        (_write('a b.pyc'), 'a b.pyc', ('--binary',)),
        (_write('a b.pyc', b'text\n'), 'a b.pyc', ()),
        (_write('über.pyc', b'text\n'), r'\303\274ber.pyc', ()),
        (_write('a b.pyc', b''), 'a b.pyc', ()),
        (lambda repo: (repo / 'calc.pyc').rename(repo / 'new.pyc'), 'new.pyc', ()),
        (_move_out, 'notes.txt', ()),
        (lambda repo: (repo / 'calc.pyc').unlink(), 'calc.pyc', ()),
        (_write('node_modules/calc.py', _CALC.encode()), 'node_modules/calc.py', _COPIES),
        (_write('node_modules/a.py', _CALC.encode() + b'# more\n'), 'node_modules/a.py', _COPIES),
    ],
    ids=[
        *('plain', 'binary', 'text', 'quoted', 'empty', 'moved', 'moved-out', 'deleted'),
        *('copied', 'copied-and-changed'),
    ],
)
def test_what_diff_wrote_behind_a_leftover_stays(
    either_task: _Task,  # noqa: F811
    edit: Callable[[Path], object],
    name: str,
    flags: tuple[str, ...],
    line: str,
) -> None:
    """Where git writes no text for the leftover itself, the first one behind it is another's."""
    either_task.track('calc.pyc', b'text\n' * 9)
    _, _, hunk = either_task.patch(_fix).partition('\n--- a/calc.py')
    more = '--- /dev/null\n+++ b/more.txt\n@@ -0,0 +1 @@\n+more\n'

    result = either_task.run(
        f'{either_task.patch(edit, flags=flags)}{line}--- a/calc.py{hunk}{more}'
    )

    assert (result.score, result.error_type) == (1.0, None), result.output
    assert result.output.endswith(f'\n{_LEFT_OUT}{name}')


def test_another_leftover_that_diff_wrote_goes_too(either_task: _Task) -> None:  # noqa: F811
    empty = either_task.patch(_write('a b.pyc', b''))
    installed = '--- /dev/null\n+++ b/node_modules/more.js\n@@ -0,0 +1 @@\n+more\n'

    result = either_task.run(f'{empty}{installed}{either_task.patch(_fix)}')

    assert (result.score, result.error_type) == (1.0, None), result.output
    assert result.output.endswith(f'\n{_LEFT_OUT}a b.pyc, node_modules/more.js')


@pytest.mark.parametrize('old', ['a/calc.py', 'a/node_modules/calc.py'], ids=['same', 'installed'])
def test_what_diff_wrote_of_a_file_that_git_only_names_stays(either_task: _Task, old: str) -> None:  # noqa: F811
    """A `.gitattributes` can tell git to write no text of a file, such as of a lock file."""
    either_task.track('.gitattributes', b'calc.py -diff\n')
    named = either_task.patch(_fix)
    _, _, hunk = either_task.patch(_fix, flags=('--text',)).partition('\n--- a/calc.py')

    result = either_task.run(f'{named}--- {old}{hunk}')

    assert (result.score, result.error_type) == (1.0, None), result.output
    assert result.output.endswith(f'\n{_LEFT_OUT}calc.py')


def test_a_leftover_goes_with_its_text_from_a_patch_with_crlf(either_task: _Task) -> None:  # noqa: F811
    """The CR at the end of a line is no part of the name in it."""
    buggy = (either_task.repo / 'calc.py').read_bytes()
    either_task.track('calc.py', buggy.replace(b'\n', b'\r\n'))
    either_task.track('old.pyc', b'text\r\n')
    fix = _write('calc.py', _FIX['calc.py'].replace('\n', '\r\n').encode())
    new = _write('new.pyc', b'more\r\n')
    patch = either_task.patch(fix, new, lambda repo: (repo / 'old.pyc').unlink())

    result = either_task.run(patch.replace('\r\n', '\n').replace('\n', '\r\n'))

    assert (result.score, result.error_type) == (1.0, None), result.output
    assert result.output.endswith(f'\n{_LEFT_OUT}new.pyc, old.pyc')
