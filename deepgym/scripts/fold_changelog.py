"""Fold the changelog fragments into CHANGELOG.md for a release.

Each PR adds its own file to ``changelog.d/`` instead of editing CHANGELOG.md, so open
PRs never conflict over the changelog. A fragment holds one or more ``### Added``,
``### Changed`` or ``### Fixed`` headings, each followed by its bullets. Run from
``deepgym/`` when preparing a release:

    python scripts/fold_changelog.py 0.7.1

It writes a ``## 0.7.1 (YYYY-MM-DD)`` section above the newest release, every fragment's
text under its heading (fragments in name order), and deletes the fragments.
"""

from __future__ import annotations

import datetime
import sys
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

HEADINGS = ('Added', 'Changed', 'Fixed')
CHANGELOG = Path('CHANGELOG.md')
FRAGMENTS = Path('changelog.d')
KEEP = '.gitkeep'
"""Keeps the folder, and the links to it, once a release has folded every fragment."""


def read_fragment(path: Path) -> dict[str, str]:
    """Return a fragment's text under each heading it has.

    A fragment holds only its headings and their entries: a line that starts with ``- ``,
    an indented line that goes on with one, and blank lines. Anything else, such as a
    ``## 0.7.2`` line that would fold in as a release, is refused.

    Raises:
        ValueError: Naming the file and line of anything else, or a heading that is not
            one of :data:`HEADINGS` or comes twice; or the fragment has no heading, or a
            heading with no text.
    """
    sections: dict[str, list[str]] = {}
    lines: list[str] | None = None
    for number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        heading = line.removeprefix('### ').strip() if line.startswith('### ') else None
        if heading in HEADINGS and heading not in sections:
            lines = sections[heading] = []
        elif lines is not None and _in_entry(line, lines):
            lines.append(line)
        elif line.strip():
            raise ValueError(
                f'{path}:{number}: {line!r} is not a first ### Added, Changed or Fixed'
                ' heading, or a line of an entry under one'
            )
    texts = {heading: '\n'.join(body).strip() for heading, body in sections.items()}
    if not texts or not all(texts.values()):
        raise ValueError(f'{path}: needs a ### heading with text under it')
    return texts


def _in_entry(line: str, lines: list[str]) -> bool:
    """Whether *line*, under a heading that so far holds *lines*, belongs to an entry."""
    if not line.strip() or line.startswith('- '):
        return True
    goes_on = line[:1].isspace() and not line.lstrip().startswith('#')  # not a heading
    return goes_on and any(earlier.startswith('- ') for earlier in lines)


def stray_problem(folder: Path) -> str | None:
    """Say what *folder* holds besides ``<name>.md`` fragments and :data:`KEEP`, which a
    fold would skip and so leave unreleased; None when it holds nothing else."""
    strays = sorted(
        path.name
        for path in folder.iterdir()
        if path.name != KEEP and not (path.suffix == '.md' and path.is_file())
    )
    return f'{folder} holds {strays}: only <name>.md fragments belong there' if strays else None


def released(changelog_text: str, version: str) -> bool:
    """Whether a changelog's text already has *version*'s section."""
    return f'\n## {version} (' in changelog_text


def repeated_entries(fragments: Iterable[Path]) -> list[str]:
    """Return the first sentences that start more than one entry, as two versions of one
    entry left by a merge do."""
    openings = Counter(
        line.removeprefix('- ').split('. ', 1)[0]
        for path in fragments
        for text in read_fragment(path).values()
        for line in text.splitlines()
        if line.startswith('- ')
    )
    return sorted(opening for opening, count in openings.items() if count > 1)


def release_section(version: str, date: str, fragments: list[Path]) -> str:
    """Return the ``## version (date)`` section that *fragments* make, headings in order."""
    texts = [read_fragment(path) for path in fragments]
    parts = [f'## {version} ({date})']
    for heading in HEADINGS:
        if under := [text[heading] for text in texts if heading in text]:
            parts += [f'### {heading}', *under]
    return '\n\n'.join(parts) + '\n\n'


def fold(version: str, date: str, changelog: Path, fragments_dir: Path) -> None:
    """Write *version*'s section above the newest release in *changelog*, then delete the
    fragments it came from. Nothing is written or deleted when the folder holds anything
    else, a fragment is malformed or *version* is already released."""
    if problem := stray_problem(fragments_dir):
        raise ValueError(problem)
    fragments = sorted(fragments_dir.glob('*.md'))
    if not fragments:
        raise ValueError(f'{fragments_dir} holds no fragment to release')
    text = changelog.read_text(encoding='utf-8')
    if released(text, version):
        raise ValueError(f'{changelog} already has a "## {version} (date)" section')
    section = release_section(version, date, fragments)
    head, _, rest = text.partition('\n## ')
    changelog.write_text(f'{head}\n{section}## {rest}', encoding='utf-8')
    for path in fragments:
        path.unlink()


if __name__ == '__main__':
    fold(sys.argv[1], datetime.date.today().isoformat(), CHANGELOG, FRAGMENTS)
