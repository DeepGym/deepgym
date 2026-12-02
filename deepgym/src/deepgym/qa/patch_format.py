"""Edit a reference patch in place, retaining its envelope and unrelated hunks."""

import hashlib
import re
from dataclasses import dataclass
from difflib import unified_diff

from deepgym.solution_runtime import _HUNK_HEADER, _LINE, _apply_hunks, _diff_path, _Lines


@dataclass(frozen=True)
class _Hunk:
    line: int
    old: int
    new: int
    removed: int
    added: int


@dataclass(frozen=True)
class PatchSection:
    """The last section for a path, relative to any earlier sections for that path."""

    prefix: int
    header: int
    stop: int
    before: str
    after: str
    hunks: tuple[_Hunk, ...]


def patch_sections(lines: list[str], files: dict[str, str]) -> dict[str, PatchSection]:
    text = [line.removesuffix('\n').removesuffix('\r') for line in lines]
    sections: dict[str, PatchSection] = {}
    cursor = previous = 0
    while cursor + 1 < len(text):
        if not (text[cursor].startswith('--- ') and text[cursor + 1].startswith('+++ ')):
            cursor += 1
            continue
        name = _diff_path(text[cursor])
        before = sections[name].after if name in sections else files[name]
        file = _Lines(before)
        # A hunk counts from the line it went to, which its header may not name.
        stop, starts = _apply_hunks(name, file, text, cursor + 2)
        headers = [
            (index, match)
            for index in range(cursor + 2, stop)
            if (match := _HUNK_HEADER.match(text[index]))
        ]
        hunks = []
        delta = 0
        for (index, match), old in zip(headers, starts, strict=True):
            removed, added = int(match[2] or 1), int(match[3] or 1)
            hunks.append(_Hunk(index, old, old + delta, removed, added))
            delta += added - removed
        after = ''.join(file.lines)
        sections[name] = PatchSection(previous, cursor, stop, before, after, tuple(hunks))
        cursor = previous = stop
    return sections


def _range(start: int, count: int, explicit: bool) -> str:
    return str(start + bool(count)) + (f',{count}' if explicit or count != 1 else '')


def _heading(template: str, old: int, removed: int, new: int, added: int) -> str:
    header = _HUNK_HEADER.match(template)
    assert header
    return (
        f'@@ -{_range(old, removed, header[2] is not None)} '
        f'+{_range(new, added, header[3] is not None)} @@' + template[header.end() :]
    )


def _blob(source: str, algorithm: str) -> str:
    data = source.encode()
    return hashlib.new(algorithm, f'blob {len(data)}\0'.encode() + data).hexdigest()


def _body(old: list[str], new: list[str], newline: str) -> list[str]:
    if old == new and old:
        # A mutant can undo the entire fix. Retain a valid native identity hunk.
        rows = ['-' + old[0], '+' + new[0], *(' ' + line for line in old[1:])]
    else:
        rows = list(unified_diff(old, new, n=max(len(old), len(new))))[3:]
    result = []
    for row in rows:
        result.append(row if row.endswith(newline) else row.removesuffix('\n') + newline)
        if not row.endswith('\n'):
            result.append('\\ No newline at end of file' + newline)
    return result


def _edit_added_line(rows: list[str], offset: int, target: str) -> list[str] | None:
    """A one-line change to an authored addition can keep every other patch byte."""
    for i, line in enumerate(rows):
        if line.startswith(('-', '\\')):
            continue
        if offset == 0:
            if line.startswith('+'):
                ending = line[len(line.rstrip('\r\n')) :]
                return [*rows[:i], '+' + target.rstrip('\r\n') + ending, *rows[i + 1 :]]
            break
        offset -= 1
    return None


def edit_patch(lines: list[str], section: PatchSection, mutated: str) -> str:
    fixed = _LINE.findall(section.after)
    target = _LINE.findall(mutated)
    start = next(
        (i for i, (a, b) in enumerate(zip(fixed, target)) if a != b), min(len(fixed), len(target))
    )
    end, new_end = len(fixed), len(target)
    while end > start and new_end > start and fixed[end - 1] == target[new_end - 1]:
        end -= 1
        new_end -= 1
    delta = new_end - end
    hunks = section.hunks
    left = next((i for i, h in enumerate(hunks) if h.new + h.added >= start), len(hunks))
    right = next((i for i in range(left, len(hunks)) if hunks[i].new > end), len(hunks))
    overlaps = hunks[left:right]
    floor = hunks[left - 1].new + hunks[left - 1].added if left else 0
    ceiling = hunks[right].new if right < len(hunks) else len(fixed)
    first = hunks[left].line if left < len(hunks) else section.stop
    last = hunks[right].line if right < len(hunks) else section.stop
    lo, hi = max(floor, start - 3), min(ceiling, end + 3)
    if overlaps:
        begin = overlaps[0].new
        finish = overlaps[-1].new + overlaps[-1].added
        rows = lines[first + 1 : last]
        if rows and rows[-1].startswith('\\'):
            rows = rows[:-1]  # The newline marker belongs to the last content line.
        # Git anchors an interior hunk by its context. Replace any edge context
        # consumed by this edit, keeping the author's zero-context hunks as written.
        if begin < start or (begin == start and rows and rows[0][0] in '+-'):
            lo = begin
        if finish > end or (finish == end and rows and rows[-1][0] in '+-'):
            hi = finish
    old = (
        overlaps[0].old - (overlaps[0].new - lo)
        if overlaps
        else lo + (hunks[left - 1].old + hunks[left - 1].removed - floor if left else 0)
    )
    removed = hi - lo + sum(h.removed - h.added for h in overlaps)
    added = hi - lo + delta
    template = lines[(overlaps or hunks)[0].line]
    newline = '\r\n' if template.endswith('\r\n') else '\n'
    heading = _heading(template.rstrip('\r\n'), old, removed, lo, added) + newline
    if not overlaps:
        # A new hunk has no function context supplied by the author.
        heading = heading[: _HUNK_HEADER.match(heading).end()] + newline
    body = None
    if len(overlaps) == 1 and lo == begin and hi == finish and delta == 0 and end == start + 1:
        body = _edit_added_line(lines[first + 1 : last], start - lo, target[start])
    if body is None:
        body = _body(
            _LINE.findall(section.before)[old : old + removed], target[lo : lo + added], newline
        )
    answer = lines.copy()
    for hunk in hunks[right:] if delta else ():
        answer[hunk.line] = _heading(
            lines[hunk.line], hunk.old, hunk.removed, hunk.new + delta, hunk.added
        )
    for i in range(section.header - 1, section.prefix - 1, -1):
        if not lines[i].startswith(('index ', 'old mode ', 'new mode ')):
            break
        if match := re.match(r'index ([0-9a-f]+)\.\.([0-9a-f]+)(?=\s|$)', lines[i]):
            algorithm = 'sha256' if _blob(section.before, 'sha256').startswith(match[1]) else 'sha1'
            oid = _blob(mutated, algorithm)[: len(match[2])]
            answer[i] = lines[i][: match.start(2)] + oid + lines[i][match.end(2) :]
            break
    answer[first:last] = [heading, *body]
    rendered = ''.join(answer)
    return rendered if lines[-1].endswith('\n') else rendered.removesuffix(newline)
