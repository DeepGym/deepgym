"""Refuse to publish a build that isn't exactly the tagged release.

The publish job runs this after ``python -m build``: ``dist/`` must hold only the tagged
version's wheel and sdist (so a tag that disagrees with the package version, or a stale
artifact, fails), and the wheel must ship the console UI and every Swagger UI file the API
reference page needs, licenses included. CHANGELOG.md must have the tagged version's
section, with no fragment left in ``changelog.d/`` (see ``scripts/fold_changelog.py``).

    python scripts/check_release.py 0.4.3
"""

from __future__ import annotations

import sys
import zipfile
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
    return None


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
