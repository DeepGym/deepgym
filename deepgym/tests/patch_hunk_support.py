"""A patch of two files, hunk by hunk, for the tests of how a patch is read."""

import pytest

from deepgym.solution_runtime import apply_patch

FILES = {name: ''.join(f'{name} {n}\n' for n in range(1, 21)) for name in 'fg'}


def file_header(name: str) -> str:
    return f'--- a/{name}\n+++ b/{name}\n'


def hunk_at(line: int, counts: tuple[int, int] = (3, 3), name: str = 'f') -> str:
    """A hunk that changes *line* of *name* between two others, so (3, 3) are the right counts."""
    return (
        f'@@ -{line - 1},{counts[0]} +{line - 1},{counts[1]} @@\n'
        f' {name} {line - 1}\n-{name} {line}\n+{name} {line} fixed\n {name} {line + 1}\n'
    )


def fixed_files(**lines: tuple[int, ...]) -> dict[str, str]:
    """The files after hunks for these *lines* of each."""
    files = dict(FILES)
    for name, numbers in lines.items():
        for n in numbers:
            files[name] = files[name].replace(f'{name} {n}\n', f'{name} {n} fixed\n')
    return files


def refused(patch: str, files: dict[str, str]) -> str:
    """Why *patch* is refused."""
    with pytest.raises(ValueError) as refusal:
        apply_patch(patch, files)
    return str(refusal.value)
