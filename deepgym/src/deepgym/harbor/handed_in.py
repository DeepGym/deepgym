"""Find the paths of an image that lead into what a grader is handed.

A Harbor grader runs this standalone in the sandbox as root (``python3 -I -S -c SOURCE PLACES
PATHS``, two lists of absolute paths), stdlib only, before anything is put in PLACES. It prints
:data:`SAID` and what :func:`find` returns. The lists are written as in Python, since a small one,
such as Debian's ``python3-minimal``, has no ``json``.
"""

from __future__ import annotations

import ast
import os
import sys
from collections.abc import Iterator, Sequence

SAID = 'deepgym-handed-in '
_MAX_LINKS = 40  # Linux's MAXSYMLINKS: one lookup follows at most 40 links


def find(places: Sequence[str], paths: Sequence[str]) -> tuple[list[str], list[str]]:
    """Those of *paths* that lead into one of *places*, and those that end in the folder right
    above one.

    A path leads into a place if any step on its way does, a link's own place and one that isn't
    there yet included, as what is handed in can put something else there.
    """
    handed = {*places, *(list(_steps(place))[-1] for place in places)}
    above = {os.path.dirname(place) for place in handed}
    ways = {path: list(_steps(path)) for path in paths}
    return (
        [
            path
            for path, way in ways.items()
            if any(os.path.commonpath((step, place)) == place for step in way for place in handed)
        ],
        [path for path, way in ways.items() if way[-1] in above],
    )


def _steps(path: str) -> Iterator[str]:
    """Each place that a lookup of absolute *path* passes. It ends at the last one."""
    here, names, links = '/', path.split('/'), 0
    while names:
        here = os.path.normpath(os.path.join(here, names.pop(0)))
        yield here
        if os.path.islink(here) and links < _MAX_LINKS:
            links += 1
            target = os.readlink(here)
            names = [*target.split('/'), *names]
            here = '/' if target.startswith('/') else os.path.dirname(here)


if __name__ == '__main__':
    found = find(*map(ast.literal_eval, sys.argv[1:]))
    print(f'\n{SAID}{ascii([*found])}')
