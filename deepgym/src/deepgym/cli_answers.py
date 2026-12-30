"""``deepgym qa ENV --answers FOLDER`` keeps the answers beside the reports, and each later QA of
the environment grades them again: a question that nobody has settled does not go away."""

from __future__ import annotations

import shlex
import shutil
import tempfile
from collections.abc import Iterator, Sequence
from itertools import count
from pathlib import Path
from typing import NamedTuple

import deepgym
from deepgym.case_text import written_out
from deepgym.factory.approval import folder_argument
from deepgym.file_writing import write_atomically
from deepgym.harbor.environment import HarborEnvironment
from deepgym.models import Environment, MultiTurnEnvironment
from deepgym.qa.answer_files import (
    WORDS,
    Answer,
    answer_suffix,
    meant_right,
    read_answers,
    words_for_none,
)
from deepgym.qa.answers import to_settle
from deepgym.qa.control_files import SHOWS, input_beside
from deepgym.qa.marks import Marks
from deepgym.qa.report import ANSWERS_CHECK, QAReport, report_dir, report_path
from deepgym.registry import environment_dir, load_environment, load_environment_dir
from deepgym.traces.schema import environment_sha256

_SOURCE = '.from'
"""In a folder of kept answers: the path of the folder that they came from."""
_GYM = '.gym'
"""Beside the folders of kept answers: what the environment held when they were graded last, as a
digest, and its folder. By the first they are found after the second has changed."""
MARKS = '.marks'
"""Beside them too: the :class:`~deepgym.qa.marks.Marks` that a changed environment is held against
(see :func:`~deepgym.qa.marks.renewed`)."""


class Kept(NamedTuple):
    """The answers that are kept for an environment."""

    folders: tuple[Path, ...]
    said: list[str]
    """What to say of where they come from."""


def keep(given: Path, target: str | Path) -> str:
    """Keep the answers in the folder *given* for *target*, in the place of those that came from it
    before. Return what was taken and how it is meant, for the terminal.

    Raises:
        ValueError: If *target* does not load or takes no answers from a folder, or *given* holds
            none.
    """
    env = loaded(target)
    suffix = answer_suffix(env)
    given = given.resolve()
    if not given.is_dir():
        raise ValueError(f'{given} is not a folder')
    answers = {Path(answer.name).name: answer for answer in read_answers(given, suffix)}
    inputs = [input_beside(answer.path).name for answer in answers.values() if answer.input]
    files = [*answers, *inputs, *([WORDS] if (given / WORDS).is_file() else [])]
    others = [path.name for path in _shown(given) if path.name not in files]
    beside = answers_place(target)
    beside.mkdir(parents=True, exist_ok=True)
    place, source = _place(beside.resolve(), given)
    gone = []
    for path in _shown(place) if place.exists() else []:
        if path.name not in files:
            gone.append(path.name)
        elif path.read_bytes() != (given / path.name).read_bytes():
            gone.append(f'{path.name} as it was')
    # Written whole before the old ones go, since *given* can be the folder that holds them.
    with tempfile.TemporaryDirectory(dir=beside, prefix='.') as aside:
        new = Path(aside, 'new')
        new.mkdir()
        for name in files:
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
    if lost := words_for_none(given, answers):
        said.append(f'Named in {WORDS}, but not here: {", ".join(map(written_out, lost))}')
    if no_answers := [name for name in others if not name.endswith(suffix)]:
        kind = f'an answer to {env.name} is a {suffix} file'
        said.append(f'Not taken from {given.name}: {", ".join(no_answers)} ({kind})')
    if shows := [name for name in others if name.endswith(suffix)]:  # All else that ends so is one.
        kind = f'a {SHOWS} file goes with a wrong answer of its name, and is not empty'
        said.append(f'Not taken from {given.name}: {", ".join(shows)} ({kind})')
    return '\n'.join(said)


def kept(target: str | Path) -> Kept:
    """The answers that are kept for *target*, for a run of QA on what it holds now. None if it does
    not load, as QA says."""
    try:
        env, beside = loaded(target), answers_place(target)
    except (OSError, ValueError):
        return Kept((), [])
    try:
        answer_suffix(env)
    except ValueError:
        return Kept(_folders(beside), [])  # QA says that it takes none.
    folder = target if isinstance(target, Path) else environment_dir(target)
    said = _bring_along(beside, env, folder)
    if beside.is_dir():
        now = f'{_digest(env)}\n{folder and folder.resolve()}'
        (beside / _GYM).write_text(now, encoding='utf-8')
    return Kept(_folders(beside), said)


def bring(folders: Sequence[Path], target: Path) -> None:
    """Keep the answers in *folders*, those of a gym, for its repaired copy *target* too."""
    beside = answers_place(target)
    beside.mkdir(parents=True, exist_ok=True)
    for folder in folders:
        _copy(folder, beside)
    kept(target)


def kept_answers(target: str | Path) -> tuple[Environment | MultiTurnEnvironment, list[Answer]]:
    """*target*, loaded, and every answer that is kept for it.

    Raises:
        ValueError: If *target* does not load, or an answer cannot be read.
    """
    env = loaded(target)
    folders = kept(target).folders
    return env, [a for folder in folders for a in read_answers(folder, answer_suffix(env))]


def next_step(report: QAReport, target: str | Path) -> str:
    """What a person can do about the answers that *report*, of *target*, leaves to them, with the
    command that settles the first one. Empty if there is none."""
    asked = [n for c in report.checks if c.name == ANSWERS_CHECK for n in to_settle(c)]
    if not asked:
        return ''
    env = folder_argument(target) if isinstance(target, Path) else target
    meant = 'right' if meant_right(asked[0]) else 'wrong'
    command = f'deepgym settle {env} {shlex.quote(asked[0])} --as {meant} --by NAME --why TEXT'
    return (
        'If the verifier is mistaken, repair it and run QA again.\n'
        f'To settle one for good, as wrong, right or open: {command}'
    )


def _bring_along(
    beside: Path, env: Environment | MultiTurnEnvironment, folder: Path | None
) -> list[str]:
    """Bring what is kept for an environment that held just what *env* does into *beside*: *env* was
    moved from there to its *folder*, or copied. Return what to say.

    Other answers can lie in *beside*, those of the version before, say. What is brought gets a name
    beside them, but the marks of a gym that was there before stay. The folder that it was in keeps
    all of it too.
    """
    now, own, others, hints, said = _digest(env), '', [], [], []
    for place in sorted(report_dir().glob('*.answers')):
        try:
            digest, _, was = (place / _GYM).read_text(encoding='utf-8').partition('\n')
        except FileNotFoundError:
            continue
        except (OSError, UnicodeDecodeError) as exc:
            said.append(f'{place / _GYM} could not be read, so nobody finds its answers: {exc}')
            continue
        if place == beside:
            own = digest
        elif digest == now:
            others.append((Path(was), place))
        elif folder and Path(was).name == folder.resolve().name and not Path(was).exists():
            hints += [(was, kept) for kept in _folders(place)]
    for was, place in others:
        if own == now and was.exists():
            continue  # One is a copy of the other, and got its share when it was made.
        came = [_copy(folder, beside) for folder in _folders(place)]
        if any(came):
            names = ', '.join(filter(None, came))
            said.append(f'Answers that were kept for {was} count here too: {names}')
        if not was.exists():  # It can come back, as when a branch is left, and finds them there.
            (place / _GYM).unlink(missing_ok=True)  # Another run of QA can be faster.
    if not own:
        there = [read_marks(place / MARKS) for _, place in others]
        # Those of a repaired copy count only if there is no other gym, with marks or without: a
        # person can have taken over what its repair has cost. Of the rest the latest count.
        there = [marks for marks in there if not (marks and marks.of_original)] or there
        if latest := max(filter(None, there), key=lambda marks: marks.at, default=None):
            beside.mkdir(parents=True, exist_ok=True)
            write_atomically(beside / MARKS, latest.model_dump_json())
    said += [
        f'Answers are kept for {was}, which is gone. If this is that environment, give them again: '
        f'--answers {kept}'
        for was, kept in hints
        if not _is_in(kept, beside)
    ]
    return said


def read_marks(note: Path) -> Marks | None:
    """What the file *note* says. None if there is none, or nobody can read it."""
    try:
        return Marks.model_validate_json(note.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def _copy(folder: Path, beside: Path) -> str:
    """Copy the answers in *folder* into *beside* and return the name that they have there. Nothing
    if they are there."""
    if _is_in(folder, beside):
        return ''
    place = next(place for place in _places(beside, folder.name) if not place.exists())
    shutil.copytree(folder, place)
    return place.name


def _is_in(folder: Path, beside: Path) -> bool:
    """Whether the answers in *folder* are kept in *beside* too, under whatever name."""

    def answers(place: Path) -> dict[str, bytes]:
        return {path.name: path.read_bytes() for path in _shown(place)}

    return any(answers(there) == answers(folder) for there in _folders(beside))


def _digest(env: Environment | MultiTurnEnvironment) -> str:
    """What *env* holds, whatever it is called now."""
    unnamed: dict[str, object] = {'name': None}
    if isinstance(env, HarborEnvironment):  # Its task goes by the name of the folder too.
        unnamed['harbor_task'] = env.harbor_task.model_copy(update={'name': 'task'})
    return environment_sha256(env.model_copy(update=unnamed))


def _folders(beside: Path) -> tuple[Path, ...]:
    if not beside.is_dir():
        return ()
    # Not with glob, which passes over a folder that it cannot read.
    return tuple(folder for folder in _shown(beside) if _shown(folder))


def loaded(target: str | Path) -> Environment | MultiTurnEnvironment:
    return load_environment_dir(target) if isinstance(target, Path) else load_environment(target)


def _shown(folder: Path) -> list[Path]:
    return sorted(path for path in folder.iterdir() if not path.name.startswith('.'))


def _place(beside: Path, given: Path) -> tuple[Path, str]:
    """The folder in *beside* for the answers in *given*, and where they come from. It has the name
    of *given*, with a number if the answers of another folder with that name are there."""
    if given.parent == beside:
        return given, _source(given)
    places = _places(beside, given.name)
    free = (place for place in places if not place.exists() or _source(place) == str(given))
    return next(free), str(given)


def _places(beside: Path, name: str) -> Iterator[Path]:
    """The folders in *beside* that answers from one called *name* can have, the best first."""
    yield beside / name
    yield from (beside / f'{name}-{number}' for number in count(2))


def _source(place: Path) -> str:
    try:
        return (place / _SOURCE).read_text(encoding='utf-8')
    except FileNotFoundError:
        return ''


def answers_place(target: str | Path) -> Path:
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
