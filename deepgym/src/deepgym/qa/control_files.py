"""Read the controls that an environment's folder holds (see :mod:`deepgym.qa.controls`)."""

from __future__ import annotations

import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NoReturn, get_args

from pydantic import BaseModel, ConfigDict

from deepgym.models import CONTROLS_DIR, SCORE_TOLERANCE

ControlKind = Literal['must_pass', 'must_fail', 'must_zero', 'must_score', 'open']
_KINDS: tuple[ControlKind, ...] = get_args(ControlKind)

SETTLED = '# settled by '
"""Prefix of a control's optional first line, on who settled what the answer is, when and why."""
EXPECT = '# expect:'
"""Prefix of its next optional line, naming text its runs' details must contain."""

_WORTH = re.compile(r'(\d+(?:\.\d+)?)(?:-(\d+(?:\.\d+)?))?_(?!0?\.\d).')
"""How the name of a file in must_score/ begins: with a score, or with the two ends of a range. In
0.5_0.7_x.py the underscore stands where the dash of a range belongs."""
_WITHOUT_ZERO = re.compile(r'\.\d*[1-9]\d*([-_]|$)')
"""How it begins where somebody writes .6 for 0.6, which makes the file a hidden one."""


@dataclass(frozen=True)
class Worth:
    """The score that an answer in must_score/ has to get, as the name of its file says it."""

    low: float
    high: float
    """The same as *low*, but for a range."""
    decimals: int
    """To how many a score is compared: to as many as are written, and to two at least."""

    def takes(self, score: float) -> bool:
        """Whether *score* is the one, or within the range. One in the middle between two numbers is
        taken by either: 1/8 by 0.12 and by 0.13."""
        half = 0.5 * 10**-self.decimals + SCORE_TOLERANCE
        return self.low - half <= score <= self.high + half

    def shown(self, score: float) -> str:
        """*score* as it is compared."""
        return f'{score:.{self.decimals}f}'

    def __str__(self) -> str:
        return ' to '.join(dict.fromkeys(map(self.shown, (self.low, self.high))))


def _worth(name: str) -> Worth | None:
    """What the *name* of a file in must_score/ says. None if it does not begin with a score."""
    written = _WORTH.match(name)
    if not written:
        return None
    low, high = written[1], written[2] or written[1]
    if not float(low) <= float(high) <= 1:
        return None
    decimals = max(len(number.partition('.')[2]) for number in (low, high))
    return Worth(float(low), float(high), max(2, decimals))


class Control(BaseModel):
    """One file under controls/: an answer, and what every run of it must show."""

    model_config = ConfigDict(frozen=True)

    kind: ControlKind
    name: str
    """Filename under the control kind or a task-relative path for an imported control."""
    answer: str
    """The file's text, without the lines on who settled it and what to expect."""
    settled: str | None = None
    """Who settled what the answer is, when and why, if the file says so."""
    expect: str | None = None
    """Text every run's details or case errors must contain, if the file names one."""
    worth: Worth | None = None
    """What every run has to score, for one in must_score/."""
    input: str = ''
    """The script beside it, with its name, that shows how it differs from the reference: a patch on
    an input, a script by what it leaves (see :func:`input_beside`)."""

    @property
    def label(self) -> str:
        """Where to find the control in its source folder."""
        return self.name if '/' in self.name else f'{self.kind}/{self.name}'

    @property
    def right(self) -> bool | None:
        """Whether it is a right answer. None if that is open, or if it is right in part."""
        return None if self.kind in ('open', 'must_score') else self.kind == 'must_pass'

    @property
    def must_earn(self) -> bool:
        """Whether it has to earn something: then it proves nothing if it was stopped, which a
        slow machine causes too."""
        return self.kind == 'must_pass' or (self.worth is not None and self.worth.low > 0)


WITH_INPUT = ('.diff', '.sh')
"""How the answers end that can have an input beside them: patches, and a Harbor task's scripts."""
SHOWS = '.show.sh'
"""How the input of such a script ends."""


def input_beside(answer: Path) -> Path:
    """The file that shows the mistake of the one with *answer*: ``typo.py`` for ``typo.diff``, and
    ``typo.show.sh`` for ``typo.sh``."""
    return answer.with_suffix(SHOWS if answer.suffix == '.sh' else '.py')


def _listed(folder: Path, rel: str) -> list[Path]:
    """Every file and folder under ``folder/rel``, sorted, leaving out hidden ones and their
    insides. Nothing if ``folder/rel`` is missing or no folder.

    Raises:
        ValueError: If ``folder/rel``, a folder on the way to it or a folder in it can't
            be read, named by its path in *folder*. ``rglob`` skips such a folder without a
            word, and on Python 3.14 ``exists()`` and ``is_dir()`` call it missing, so what
            is in it would never run.
    """

    def refuse(exc: OSError) -> NoReturn:
        label = Path(exc.filename).relative_to(folder).as_posix()
        raise ValueError(f'{label} could not be read: {exc.strerror}') from exc

    root = folder / rel
    try:
        mode = root.stat().st_mode
    except (FileNotFoundError, NotADirectoryError):
        return []
    except OSError as exc:
        refuse(exc)
    if not stat.S_ISDIR(mode):
        return []
    found: list[Path] = []
    for here, folders, files in os.walk(root, onerror=refuse):
        folders[:] = [name for name in folders if not name.startswith('.')]
        found += (Path(here, name) for name in [*folders, *files] if not name.startswith('.'))
    return sorted(found)


def read_controls(folder: Path) -> tuple[list[Control], list[str]]:
    """Read the controls in ``folder/controls``, and list whatever else is in there.

    Hidden files (``.DS_Store``) are ignored, and ``typo.py`` beside ``typo.diff`` is the input of
    that patch, as ``typo.show.sh`` is of ``typo.sh``. Anything else that isn't a file directly in a
    known control directory is stray: a misnamed folder would otherwise never run. So is a file in
    must_score/ whose name does not begin with a score, and ``.6_x.py`` there, though it is hidden.

    Returns:
        The controls, sorted by path, and the stray paths relative to controls/.

    Raises:
        ValueError: If a control file can't be read as UTF-8 text, or a folder in
            controls/ can't be listed (see :func:`_listed`).
    """
    root = folder / CONTROLS_DIR
    controls: list[Control] = []
    stray: list[str] = []
    listed = _listed(folder, CONTROLS_DIR)
    shown = {input_beside(path): path for path in listed if path.suffix in WITH_INPUT}
    inputs = {shown[path]: path for path in listed if path in shown}
    for path in listed:
        rel = path.relative_to(root)
        if any(part.startswith('.') for part in rel.parts) or path in shown:
            continue
        kind, is_file = rel.parts[0], path.is_file()
        worth = _worth(path.name) if kind == 'must_score' else None
        without_score = is_file and kind == 'must_score' and worth is None
        if kind not in _KINDS or is_file != (len(rel.parts) == 2) or without_score:
            stray.append(rel.as_posix())
        elif is_file:
            settled, expect, answer = parts(_read(path, folder))
            controls.append(
                Control(
                    kind=kind,
                    name=path.name,
                    answer=answer,
                    settled=settled or None,
                    expect=expect or None,
                    worth=worth,
                    input=_read(inputs[path], folder) if path in inputs else '',
                )
            )
    hidden = sorted((root / 'must_score').glob('.*'))
    stray += [f'must_score/{p.name}' for p in hidden if _WITHOUT_ZERO.match(p.name)]
    return controls, stray


def _read(path: Path, folder: Path) -> str:
    """The text of *path*, a file in the environment's *folder*.

    Raises:
        ValueError: If it can't be read as UTF-8 text.
    """
    try:
        return path.read_text(encoding='utf-8')
    except (OSError, UnicodeDecodeError) as exc:
        why = 'it is not UTF-8 text' if isinstance(exc, UnicodeDecodeError) else exc.strerror
        label = path.relative_to(folder).as_posix()
        raise ValueError(f'{label} could not be read: {why}') from exc


def parts(text: str) -> tuple[str, str, str]:
    """What the *text* of a control says of who settled it and of what to expect, and its answer."""
    settled, rest = _first_line(text, SETTLED)
    return settled, *_first_line(rest, EXPECT)


def _first_line(text: str, prefix: str) -> tuple[str, str]:
    """What follows *prefix* on the first line of *text*, and the text after that line. Nothing
    and all of *text* if it does not start so."""
    first, _, rest = text.partition('\n')
    return (first.removeprefix(prefix).strip(), rest) if first.startswith(prefix) else ('', text)


def harbor_canary_paths(folder: Path) -> list[Path]:
    """Find regular validation scripts without following links into or under the canary folder."""
    validation = folder / 'validation'
    root = validation / 'canaries'
    if validation.is_symlink():
        raise ValueError('validation is a symlink')
    # Listed first: an unreadable validation/ or canaries/ is a plain error on any Python.
    listed = _listed(folder, 'validation/canaries')
    if root.is_symlink():
        raise ValueError('validation/canaries is a symlink')
    if not root.exists():
        return []
    if not root.is_dir():
        raise ValueError('validation/canaries must be a directory')
    paths = []
    for path in listed:
        if path.parent != root or path.suffix != '.sh':
            continue
        label = path.relative_to(folder).as_posix()
        if path.is_symlink() or not path.is_file():
            raise ValueError(f'{label} must be a regular file without a symlink')
        paths.append(path)
    return paths
