"""Generate independently applicable partial answers from the hunks of a reference diff."""

from collections.abc import Iterator
from pathlib import Path

from deepgym.solution_runtime import (
    _HUNK_HEADER,
    _LINE,
    _apply_hunks,
    _diff_path,
    _Lines,
    apply_patch,
)


def _render(
    old: str, new: str, start: int, removed: int, added: int, suffix: str, body: list[str]
) -> str:
    heading = f'@@ -{start + bool(removed)},{removed} +{start + bool(added)},{added} @@{suffix}'
    return '\n'.join((old, new, heading, *body, ''))


def _hunks(reference: str, files: dict[str, str]) -> Iterator[str]:
    """Yield one diff per hunk, with line numbers relative to the pristine file."""
    lines = [line.removesuffix('\n').removesuffix('\r') for line in _LINE.findall(reference)]
    # A second file header for the same path is relative to the previous section's output.
    # Track where its surviving lines came from. An added line has no pristine coordinate.
    origins: dict[str, list[int | None]] = {}
    edited: dict[str, _Lines] = {}
    index = 0
    while index + 1 < len(lines):
        if not (lines[index].startswith('--- ') and lines[index + 1].startswith('+++ ')):
            index += 1
            continue
        old, new = lines[index : index + 2]
        path = _diff_path(old)
        source = origins.get(path)
        if source is None:
            source = list(range(len(_LINE.findall(files[path]))))
        updated: list[int | None] = []
        cursor = 0
        file = edited.setdefault(path, _Lines(files[path]))
        # The hunks as they were read: a header may count its lines wrong.
        applied = _apply_hunks(path, file, lines, index + 2)
        for body, index, start, old_count, new_count, _ in applied:
            header = _HUNK_HEADER.match(lines[body - 1])
            assert header is not None  # _apply_hunks read this header.
            updated.extend(source[cursor:start])
            cursor = start
            suffix = lines[body - 1][header.end() :]
            for line in lines[body:index]:
                tag = line[:1] or ' '
                if tag == '+':
                    updated.append(None)
                elif tag == ' ':
                    updated.append(source[cursor])
                cursor += tag in ('-', ' ')
            if old_count:
                first = source[start]
                if first is None or any(source[start + n] != first + n for n in range(old_count)):
                    raise ValueError(f'{path}: hunk at line {header[1]} depends on an earlier edit')
            elif start < len(source) and source[start] is not None:
                first = source[start]
            elif start and source[start - 1] is not None:
                first = source[start - 1] + 1
            elif not source:
                first = 0
            else:
                raise ValueError(
                    f'{path}: insertion at line {header[1]} depends on an earlier edit'
                )
            yield _render(old, new, first, old_count, new_count, suffix, lines[body:index])
        origins[path] = updated + source[cursor:]


def _edit_blocks(patch: str) -> Iterator[str]:
    """Isolate each contiguous change, keeping its neighboring reference context."""
    old, new, heading, text = patch.split('\n', 3)
    header = _HUNK_HEADER.match(heading)
    assert header is not None  # _hunks rendered this header.
    cursor = int(header[1]) - bool(int(header[2]))
    groups: list[tuple[bool, list[str]]] = []
    for line in text.removesuffix('\n').split('\n'):
        if line.startswith('\\'):
            if not groups:
                raise ValueError('Unexpected newline marker before the first line of a hunk')
        else:
            changed = line.startswith(('+', '-'))
            if not groups or groups[-1][0] != changed:
                groups.append((changed, []))
        groups[-1][1].append(line)
    for i, (changed, lines) in enumerate(groups):
        if changed:
            left = groups[i - 1][1] if i else []
            right = groups[i + 1][1] if i + 1 < len(groups) else []
            context_before = sum(not line.startswith('\\') for line in left)
            body = left + lines + right
            removed = sum(not line.startswith(('+', '\\')) for line in body)
            added = sum(not line.startswith(('-', '\\')) for line in body)
            yield _render(
                old, new, cursor - context_before, removed, added, heading[header.end() :], body
            )
        cursor += sum(not line.startswith(('+', '\\')) for line in lines)


def isolated_hunk_controls(reference: str, files: dict[str, str]) -> dict[Path, str]:
    """Return must-fail probes from the reference's independently applicable partial edits.

    Split a hunk that reproduces the entire fix into edit blocks separated by unchanged context.
    A malformed reference or a hunk that cannot be applied independently raises ValueError.
    """
    fixed = apply_patch(reference, files)
    controls = {}
    for number, patch in enumerate(_hunks(reference, files), start=1):
        try:
            partial = apply_patch(patch, files)
        except ValueError as exc:
            raise ValueError(f'Reference hunk {number} cannot be isolated: {exc}') from exc
        if partial == files:
            continue
        path = Path('controls', 'must_fail', f'deepgym_hunk_{number}')
        if partial != fixed:
            controls[path] = patch
            continue
        for edit_number, edit in enumerate(_edit_blocks(patch), start=1):
            partial = apply_patch(edit, files)
            if partial != files and partial != fixed:
                controls[path.with_name(f'{path.name}_edit_{edit_number}')] = edit
    return controls
