"""Refuse to publish a build that isn't exactly the tagged release.

The publish job runs this after ``python -m build``: ``dist/`` must hold only the tagged
version's wheel and sdist (so a tag that disagrees with the package version, or a stale
artifact, fails), and the wheel must ship the console UI and every Swagger UI file the API
reference page needs, licenses included. No file of either may hold a path in somebody's home
folder, but for the examples in docs and tests. CHANGELOG.md must have the tagged version's
section, with no fragment left in ``changelog.d/`` (see ``scripts/fold_changelog.py``).

    python scripts/check_release.py 0.4.3
"""

from __future__ import annotations

import re
import sys
import tarfile
import zipfile
from collections.abc import Iterable, Iterator
from pathlib import Path

from fold_changelog import CHANGELOG, FRAGMENTS, released, stray_problem

CONSOLE_INDEX = 'deepgym/console/static/index.html'
SWAGGER_UI = 'deepgym/console/swagger_ui'
# The script and the stylesheet the API reference page loads, and the notices they ship with.
SWAGGER_UI_FILES = (
    'LICENSE',
    'NOTICE',
    'swagger-ui-bundle.js',
    'swagger-ui-bundle.js.LICENSE.txt',
    'swagger-ui.css',
)
# A web address is passed over, since its own path can start that way. It ends where a path does,
# and before what it asks for.
HOME_PATH = re.compile(
    rb"""https?://[^\s"'`\\<>(){}\[\]$*,;|?#]+|(/(?:Users|home)/(?!\.)[^/\s"'`\\<>(){}\[\]$*,;:|]+)"""
)
# Those that are nobody's: macOS's shared folder, the users of E2B's, Daytona's, DeepGym's and
# GitHub's machines, and a file in the home folder a build's commands get.
NOBODYS = {
    b'/Users/Shared',
    b'/home/user',
    b'/home/daytona',
    b'/home/dgagent',
    b'/home/runner',
    b'/home/auth.json',
}


def release_problem(version: str, dist: Path) -> str | None:
    """Return why *dist* isn't a clean build of *version*, or None if it is.

    Args:
        version: The release version, the tag without its leading ``v``.
        dist: The directory ``python -m build`` wrote to.

    Returns:
        A message naming the problem, or None.
    """
    wheel = f'deepgym-{version}-py3-none-any.whl'
    expected = {wheel, f'deepgym-{version}.tar.gz'}
    found = {path.name for path in dist.iterdir()}
    if found != expected:
        return f'{dist} holds {sorted(found)}, expected {sorted(expected)}'
    with zipfile.ZipFile(dist / wheel) as archive:
        shipped = set(archive.namelist())
    if CONSOLE_INDEX not in shipped:
        return f'{wheel} has no console UI ({CONSOLE_INDEX})'
    vendored = {f'{SWAGGER_UI}/{name}' for name in SWAGGER_UI_FILES}
    if missing := sorted(vendored - shipped):
        return f'{wheel} lacks the API reference files {missing}'
    return home_path_problem(_shipped(dist / wheel, dist / f'deepgym-{version}.tar.gz'))


def home_path_problem(files: Iterable[tuple[str, bytes]]) -> str | None:
    """Return which of *files*, each a name and its content, hold a path in somebody's home
    folder, or None if none does. The path stays out of the message: it names the person, and
    the publish job's log is public."""
    found = [
        name
        for name, content in files
        # A web address leaves no path, and a full stop after one ends a sentence.
        if any(path and path.rstrip(b'.') not in NOBODYS for path in HOME_PATH.findall(content))
    ]
    return f"a path in somebody's home folder is in {', '.join(found)}" if found else None


def _shipped(wheel: Path, sdist: Path) -> Iterator[tuple[str, bytes]]:
    """Every file of both archives but the sdist's docs and tests, whose examples hold the paths
    of made-up people."""
    with zipfile.ZipFile(wheel) as archive:
        for name in archive.namelist():
            yield f'{wheel.name}/{name}', archive.read(name)
    with tarfile.open(sdist) as archive:
        for member in archive:
            name = member.name.partition('/')[2]
            if member.isfile() and not name.startswith(('docs/', 'tests/')):
                yield f'{sdist.name}/{name}', archive.extractfile(member).read()


def changelog_problem(version: str, changelog: Path, fragments: Path) -> str | None:
    """Return why *changelog* doesn't record *version*, or None if it does.

    Args:
        version: The release version, the tag without its leading ``v``.
        changelog: The CHANGELOG.md to read.
        fragments: The folder of changes not yet folded into it.

    Returns:
        A message naming the problem, or None.
    """
    if problem := stray_problem(fragments):
        return problem
    if left := sorted(path.name for path in fragments.glob('*.md')):
        return f'{fragments} still holds {left}: run scripts/fold_changelog.py {version}'
    if not released(changelog.read_text(encoding='utf-8'), version):
        return f'{changelog} has no "## {version} (date)" section'
    return None


if __name__ == '__main__':
    version = sys.argv[1]
    sys.exit(
        release_problem(version, Path('dist')) or changelog_problem(version, CHANGELOG, FRAGMENTS)
    )
