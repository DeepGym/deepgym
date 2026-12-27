"""What the agent of a build leaves to the person who approves the gym: the end of ``SOURCE.md``."""

from __future__ import annotations

import re
from pathlib import Path

from deepgym.qa.evidence import printable, quoted
from deepgym.redaction import Scrub

_HEADING = re.compile(r'^#+ *check before you approve\b.*$', re.I | re.M)
"""The heading that ``authoring.md`` asks for. It is the last one: what follows it is the list."""


def open_points(note: Path, scrub: Scrub, last_words: str) -> str:
    """Tell what the agent wrote at the end of *note*, the ``SOURCE.md`` of its gym, for a person to
    check: whole, but without what *scrub* takes out. If there is no such list, say so and give its
    *last_words*, which often name the same."""
    text = note.read_text(encoding='utf-8', errors='replace') if note.is_file() else ''
    found = _HEADING.search(text)
    if not found or not (points := text[found.end() :].strip()):
        notes = f' Its notes are in {note}.' if text else ''
        said = f' It said last:\n\n{quoted(last_words)}' if last_words else ''
        return f'The agent left no list of what to check before you approve the gym.{notes}{said}'
    return (
        f'Check this before you approve the gym. The agent wrote it in {note}:\n\n'
        f'{quoted(printable(scrub([points])[0]))}'
    )
