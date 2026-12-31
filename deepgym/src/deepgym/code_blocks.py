"""The fenced blocks in what a model wrote.

A block ends at the next fence, wherever on its line that one stands. But a fence can also be in
the block's own text: in a line that a diff changes or shows, as in a patch for a README, and in a
string of a program, as in a docstring with an example. Such a one ends nothing, unless it is
the first in a program and looks just like the end of the block.

This runs on the trainer's machine, over whatever a model wrote. So it reads no character more
than a few times, and it does not ask Python's parser, which some texts exhaust.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

from deepgym.solution_runtime import _HUNK_TAGS, _counted_end, _past_blank

_FENCE = '```'
_TICKS = re.compile(r'`{3,}')
# How the diff of a file begins. The log of a test has lines like its first one: Go prints
# "--- PASS: " and a name, and some tools print a whole diff, but indented.
_DIFF = re.compile(r'^[ \t]*(?:diff --git |--- .*\n\+\+\+ )', re.MULTILINE)
_NAMED = re.compile(r'`{3,}[\w+-]+\n')
_PATCH_OPENS = re.compile(r'```(?:diff|patch)?[^\S\n]*\n', re.IGNORECASE)
_HUNK = re.compile(r'@@ -\d+(?:,(\d{1,9}))? \+\d+(?:,(\d{1,9}))? @@')
# What follows a hunk while its diff goes on, or right behind the diff if that is in a block.
_GOES_ON = re.compile(r'@@ |diff |Index: ')
_CLOSES = re.compile(r'(```+)\s*\Z')
# How most blocks end: with a bare fence that is first on its line, or right behind the code. But
# behind a quote it can begin a string, and behind a hash an example in comments.
_FIRST = re.compile(r' {0,3}```(?![\w+-])')
_GLUED = re.compile(r'(?<=[^\s"\'#`])```(?!\S)')
# What a program is read by: a string, first those in three quotes; an example in comments, from
# its fence to the next; any other comment, up to a fence; and a fence outside of all these. A
# group matches only where a string has no end.
_PIECE = re.compile(
    r'"""[^"\\]*(?:(?:\\(?:.|\Z)|"(?!""))[^"\\]*)*(?:"""|()\Z)|'
    r"'''[^'\\]*(?:(?:\\(?:.|\Z)|'(?!''))[^'\\]*)*(?:'''|()\Z)|"
    r'"[^"\\\n]*(?:\\(?:.|\Z)[^"\\\n]*)*(?:"|())|'
    r"'[^'\\\n]*(?:\\(?:.|\Z)[^'\\\n]*)*(?:'|())|"
    r'#[ \t]*```[^\n]*\n(?:[ \t]*#(?![ \t]*```)[^\n]*\n)*[ \t]*#[ \t]*```|'
    r'#(?:(?!```)[^\n])*|```',
    re.DOTALL,
)


def fenced_blocks(
    text: str, opens: re.Pattern[str], *, left_open: bool = False
) -> Iterator[tuple[int, int]]:
    """Yield where each block of *text* that begins with a fence like *opens* starts and ends.

    With *left_open*, a fence that names a language begins one also where it ends the one before.
    A model can break off in the middle of its code and start again without a closing fence.
    """
    seen, at, read = _without_hunk_fences(text), 0, 0
    while begin := opens.search(seen, at):
        start = begin.end()
        end = _next_fence(text, seen, start)
        if end is None:
            return
        # What was read once isn't read again for each fence in it.
        if start >= read and _can_be_quoted(seen, start, end):
            outside, read = _first_outside(seen, start)
            end = end if outside is None else outside
        yield start, end
        at = end if left_open and _NAMED.match(seen, end) else end + len(_FENCE)


def patch_block(text: str) -> str | None:
    """Return what is in the first block of *text* that holds a diff, or None if none does."""
    seen = _without_hunk_fences(text)
    for begin in _PATCH_OPENS.finditer(seen):
        end = _next_fence(text, seen, begin.end())
        if end is not None and _DIFF.search(text, begin.end(), end):
            return text[begin.end() : end]
    return None


def holds_diff(text: str) -> bool:
    """Whether a line of *text* begins the diff of a file."""
    return bool(_DIFF.search(text))


def is_unfenced(text: str) -> bool:
    """Whether each fence in *text* is in a string or an example in comments, as in a program that
    was sent without a block around it."""
    return _first_outside(text, 0)[0] == len(text)


def _can_be_quoted(text: str, start: int, end: int) -> bool:
    """Whether the first fence of the block from *start* on, the one at *end*, can be in a string
    or a comment of it.

    A block can show one end of a docstring only, as a diff often does, and the next quotes are
    then in another block. So if that fence looks like the end of a block, it is it, and in a
    diff any fence that is in no line of a hunk.
    """
    line = text.rfind('\n', 0, end) + 1
    is_end = _FIRST.match(text, line) or _GLUED.match(text, end)
    return not (is_end or _DIFF.search(text, start, end))


def _next_fence(text: str, seen: str, start: int) -> int | None:
    """The index of the first fence of the reply itself from *start* on, or None without one.
    If the only fences there are a diff's own, the block was not ended: it has all the rest."""
    end = seen.find(_FENCE, start)
    if end < 0:
        return len(text) if text.find(_FENCE, start) >= 0 else None
    return end


def _without_hunk_fences(text: str) -> str:
    """*text* with as many other characters for each fence in the lines of a diff's hunks."""
    if _FENCE not in text or '\n@@ -' not in text:
        return text
    lines = text.split('\n')
    bare = [line.removesuffix('\r') for line in lines]
    n, in_diff, opened = 0, False, 0
    while n < len(lines):
        # A hunk stands behind the names of its file or behind another hunk.
        header = _HUNK.match(bare[n]) if in_diff else None
        in_diff = bool(header) or bare[n].startswith('+++ ') or (in_diff and not bare[n].strip())
        begin = n = n + 1
        if header:
            counts = int(header[1] or 1), int(header[2] or 1)
            n, sure = _hunk_end(bare, begin, counts, opened)
            # Without a fence in front there is no block that its last line could end.
            sure = sure if opened else n
            lines[begin:sure] = [line.replace(_FENCE, '...') for line in lines[begin:sure]]
        for ticks in _TICKS.findall('\n'.join(lines[begin - 1 : n])):
            opened = len(ticks)
    return '\n'.join(lines)


def _hunk_end(
    lines: list[str], begin: int, counts: tuple[int, int], opened: int
) -> tuple[int, int]:
    """Return the index after a hunk's last line, and the one after its last line in which a
    fence is surely the file's.

    If the diff goes on, or its block ends, the hunk has all the lines up to there, as a header
    can count them wrong. Else what follows can be text that looks like more of them, and only
    the counted ones are the hunk's. A fence in the last one can then be the block's end.
    """
    counted = _counted_end(lines, begin, counts)
    end = begin if counted is None else counted
    while end < len(lines) and lines[end][:1] in _HUNK_TAGS and (lines[end] or counted is None):
        end += 1
    ahead = ''.join(lines[(at := _past_blank(lines, end)) : at + 1])
    goes_on = bool(_GOES_ON.match(ahead))
    closes = _CLOSES.match(ahead)
    # A longer fence ends only a block that a longer one opened. Else it can open the next one.
    sure = goes_on or bool(closes and (opened > 3 or closes[1] == _FENCE))
    if not sure:
        end = begin if counted is None else counted
    last = end - 1
    while last > begin and not lines[last]:
        last -= 1
    sure = sure and _keeps_fence(lines[last], goes_on or last + 1 == counted)
    return end, end if sure else last


def _keeps_fence(line: str, context: bool) -> bool:
    """Whether a fence in a hunk's last *line* is the file's if the diff or its block goes on.

    One behind other text is not, unless in a string, and one alone only if the line is a changed
    one or surely *context*. A model can put the end of the block there, and one more below.
    """
    at = line.find(_FENCE)
    if at < 0 or _first_outside(line, 1)[0] == len(line):
        return True
    return not line[1:at].strip() and (context or line[0] != ' ')


def _first_outside(text: str, start: int) -> tuple[int | None, int]:
    """Return the index of the first fence from *start* on that is in no string and no example in
    comments, and how far *text* was read for it.

    Without such a fence it is the text's length. It is None if a string before it has no end, as
    in prose with an apostrophe: that is no program, or not a whole one.
    """
    for piece in _PIECE.finditer(text, start):
        if piece.lastindex:
            return None, piece.end()
        if piece[0] == _FENCE:
            return piece.start(), piece.start()
    return len(text), len(text)
