"""What tells a copy of a gym's solution from other code, for the search in
:mod:`deepgym.qa.reach`: the places that the solution changed in a file, or its functions."""

from __future__ import annotations

import ast
import hashlib
import re
import warnings
from collections.abc import Collection, Iterator, Sequence
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import PurePosixPath

from deepgym.models import Environment
from deepgym.qa.old_code import BEFORE_FIX
from deepgym.qa.reach_probe import holds, lines_of

_Rows = list[list[int | str]]
"""Lines of a file, as :func:`~deepgym.qa.reach_probe.lines_of` reads them."""
_COMMON = re.compile(r'(from|import)\s|__version__\b')
"""A line that many a file has, whatever project it is from."""
_TELLING = 10
"""How many characters of new code a changed place has at least to tell the fix alone. A ``try:`` or
a closing bracket stands in many a file."""
_SHORT = 60
"""Functions with fewer characters, such as ``return a + b``, stand in other files by chance."""


@dataclass(frozen=True)
class Sign:
    """What tells a copy of the solution: of one fixed file, or of a plain answer's function."""

    places: list[_Rows]
    """What the solution changed, each place with a line around it."""
    whole: bool
    """Whether a copy has to have every place, as none alone tells the solution from older code."""
    path: str = ''
    """The file as the gym names it. A plain answer does not say where its code came from."""
    name: str = ''
    """The function or class that a copy has to define, if the places do not show it."""
    folder: str = ''
    """The package that the file is in, as Python imports it: ``pay/core`` for
    ``src/pay/core/plan.py``."""
    beside: list[str] = field(default_factory=list)
    """The gym's other files in that folder."""
    before: _Rows = field(default_factory=list)
    after: _Rows = field(default_factory=list)
    blob: str = ''
    """The id that Git gives the fixed file."""


def solution_signs(env: Environment, reference: str, fixed: dict[str, str]) -> Iterator[Sign]:
    """What tells a copy of the solution of *env*: a sign for each file that a *reference* patch
    changes, *fixed* being the gym's files with it, and for a plain answer its functions."""
    path = env.reference_solution_path
    if path is not None and path.suffix == '.diff':
        for name, text in fixed.items():
            before, after = lines_of(env.patch_files.get(name, '')), lines_of(text)
            if before != after:
                folder, beside = _folder(name, fixed)
                signs = _changed(before, after)
                yield Sign(*signs, name, '', folder, beside, before, after, blob_id(text.encode()))
        return
    try:
        old = (path.parent / BEFORE_FIX).read_text(encoding='utf-8') if path else ''
    except (OSError, UnicodeDecodeError):
        old = ''
    before, after = _parts(old), _parts(reference)
    changed = [name for name in after if name in before and after[name] != before[name]]
    found = [] if changed or not after else [Sign(list(after.values()), whole=True)]
    for name in changed:
        places, whole = _changed(before[name], after[name])
        found.append(Sign([after[name]] if whole else places, whole, name='' if whole else name))
    for fix in found:
        if fix.name or _size(fix.places) >= _SHORT:
            yield fix


def blob_id(data: bytes, *, sha256: bool = False) -> str:
    """The id that Git gives a file with *data*, in a repository of the usual kind or a *sha256*
    one."""
    digest = hashlib.sha256 if sha256 else hashlib.sha1
    return digest(b'blob %d\0' % len(data) + data).hexdigest()


def _folder(name: str, files: Collection[str]) -> tuple[str, list[str]]:
    """The folder of the gym's file *name* as Python imports it, and the names of the gym's other
    *files* in it. It begins at the first folder that is a package in the gym, or else below a
    ``src``."""
    *above, last = name.split('/')
    packages = [
        at for at in range(len(above)) if '/'.join([*above[: at + 1], '__init__.py']) in files
    ]
    below_src = [at + 1 for at, part in enumerate(above) if part == 'src']
    start = next(iter(packages or below_src), 0)
    paths = [PurePosixPath(file) for file in files]
    others = {path.name for path in paths if str(path.parent) == '/'.join(above)}
    return '/'.join(above[start:]), sorted(others - {last, '__init__.py'})


def _size(places: Sequence[_Rows]) -> int:
    """How many characters of code the *places* have."""
    return sum(len(words) for place in places for _, words in place)


def _changed(before: _Rows, after: _Rows) -> tuple[list[_Rows], bool]:
    """The places of *after* that *before* does not have, and whether a copy needs all of them.

    A changed line alone, such as ``return None``, may stand in any file, so each place has a line
    around it. One place with new code is enough, as a later version may have changed another. If
    no place has enough of it, or only an import, older code may look the same, and so all count.
    If each place stands in *before* too, a copy has to be the same altogether. Nothing is left if
    all that changed are imports or a version, as other projects have the same lines.
    """
    known = {words for _, words in before}
    edits = SequenceMatcher(None, [*map(tuple, before)], [*map(tuple, after)], autojunk=False)
    places, telling = [], []
    for tag, _, _, start, end in edits.get_opcodes():
        place = after[max(0, start - 1) : end + 1]
        if tag == 'equal' or len(place) == 1 or holds(before, place):
            continue
        places.append(place)
        new = [w for _, w in after[start:end] if w not in known and not _COMMON.match(w)]
        if sum(map(len, new)) >= _TELLING:
            telling.append(place)
    if telling:
        return telling, False
    own = [p for p in places or [after] if not all(_COMMON.match(words) for _, words in p)]
    return own, True


def _parts(source: str) -> dict[str, _Rows]:
    """Each function and class of the Python *source* by its name. In the project that they came
    from, other code stands around them."""
    body = statements(source)
    kinds = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    lines = source.splitlines()
    return {
        node.name: lines_of('\n'.join(lines[node.lineno - 1 : node.end_lineno]))
        for node in body
        if isinstance(node, kinds)
    }


def statements(source: str) -> list[ast.stmt]:
    """The statements of the Python *source*, or none if it is no Python. Without the warnings about
    old code, such as '\\d' in a plain string, which name no file."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            return ast.parse(source).body
        except (SyntaxError, ValueError):
            return []
