"""Read the text files of an environment folder."""

from __future__ import annotations

from pathlib import Path


def read_text(path: Path, newline: str | None = None) -> str:
    """The text of the file *path*. With *newline* '' its carriage returns stay, as for
    :func:`open`.

    Raises:
        ValueError: If it is not UTF-8 text. It says which file and which line.
        OSError: If it can't be read.
    """
    try:
        with path.open(encoding='utf-8', newline=newline) as file:
            return file.read()
    except UnicodeDecodeError as exc:
        line = exc.object.count(b'\n', 0, exc.start) + 1
        name = f'{path.parent.name}/{path.name}'
        raise ValueError(
            f'{name} is not UTF-8 text: save it as UTF-8, and look at line {line}'
        ) from exc
