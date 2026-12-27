"""``deepgym qa ENV --answers FOLDER`` keeps the answers beside the reports, and each later QA of
the environment grades them again: a question that nobody has settled does not go away."""

from __future__ import annotations

import tempfile
from itertools import count
from pathlib import Path

import deepgym
from deepgym.qa.answers import answer_suffix, read_answers
from deepgym.qa.report import report_path
from deepgym.registry import environment_dir, load_environment, load_environment_dir

_SOURCE = '.from'
"""In a folder of kept answers: the path of the folder that they came from."""


def keep(given: Path, target: str | Path) -> str:
    """Keep the answers in the folder *given* for *target*, in the place of those that came from it
    before. Return what was taken and how it is meant, for the terminal.

    Raises:
        ValueError: If *target* does not load or takes no answers from a folder, or *given* holds
            none.
    """
    env = load_environment_dir(target) if isinstance(target, Path) else load_environment(target)
    suffix = answer_suffix(env)
    given = given.resolve()
    if not given.is_dir():
        raise ValueError(f'{given} is not a folder')
    answers = {Path(answer.name).name: answer for answer in read_answers(given, suffix)}
    others = [path.name for path in _shown(given) if path.name not in answers]
    beside = _beside(target)
    beside.mkdir(parents=True, exist_ok=True)
    place, source = _place(beside.resolve(), given)
    gone = []
    for path in _shown(place) if place.exists() else []:
        if path.name not in answers:
            gone.append(path.name)
        elif path.read_bytes() != (given / path.name).read_bytes():
            gone.append(f'{path.name} as it was')
    # Written whole before the old ones go, since *given* can be the folder that holds them.
    with tempfile.TemporaryDirectory(dir=beside, prefix='.') as aside:
        new = Path(aside, 'new')
        new.mkdir()
        for name in answers:
            (new / name).write_bytes((given / name).read_bytes())
        (new / _SOURCE).write_text(source, encoding='utf-8')
        if place.exists():
            place.rename(Path(aside, 'old'))
        new.rename(place)
    said = [f'Answers kept in {place}, for each later QA too']
    for meant in ('wrong', 'right'):
        if names := [n for n, answer in answers.items() if answer.right == (meant == 'right')]:
            said.append(f'Meant as {meant}: {", ".join(names)}')
    if gone:
        said.append(f'No longer kept from {given.name}: {", ".join(gone)}')
    if others:
        kind = f'an answer to {env.name} is a {suffix} file'
        said.append(f'Not taken from {given.name}: {", ".join(others)} ({kind})')
    return '\n'.join(said)


def kept(target: str | Path) -> tuple[Path, ...]:
    """The folders of answers that are kept for *target*. None if it does not load, as QA says."""
    try:
        beside = _beside(target)
    except ValueError:
        return ()
    if not beside.is_dir():
        return ()
    # Not with glob, which passes over a folder that it cannot read.
    return tuple(folder for folder in _shown(beside) if _shown(folder))


def _shown(folder: Path) -> list[Path]:
    return sorted(path for path in folder.iterdir() if not path.name.startswith('.'))


def _place(beside: Path, given: Path) -> tuple[Path, str]:
    """The folder in *beside* for the answers in *given*, and where they come from. It has the name
    of *given*, with a number if the answers of another folder with that name are there."""
    if given.parent == beside:
        return given, _source(given)
    places = (beside / (f'{given.name}-{n}' if n > 1 else given.name) for n in count(1))
    free = (place for place in places if not place.exists() or _source(place) == str(given))
    return next(free), str(given)


def _source(place: Path) -> str:
    try:
        return (place / _SOURCE).read_text(encoding='utf-8')
    except FileNotFoundError:
        return ''


def _beside(target: str | Path) -> Path:
    """The folder beside the reports that holds the answers for *target*. It goes by the folder of
    *target*, whatever name that is registered under. One of DeepGym's own goes by its name, as each
    installation has another folder.

    Raises:
        ValueError: If no environment has the name *target*.
    """
    folder = target if isinstance(target, Path) else environment_dir(target)
    if folder is None:
        return report_path(str(target), None).with_suffix('.answers')
    folder, library = folder.resolve(), Path(deepgym.__file__).resolve().parent / 'envs'
    if folder.is_relative_to(library):
        report = report_path(folder.relative_to(library).as_posix(), None)
    else:
        report = report_path(folder.name, str(folder))
    return report.with_suffix('.answers')
