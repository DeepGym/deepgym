"""The answers that somebody wrote without seeing the verifier (:mod:`deepgym.qa.answers`), as they
lie in a folder.

A folder holds one file for each answer, in the form of the reference. One that is named ``right``,
``right_1``, ``right_2_other_way`` and so on is meant as right, and any other as wrong. A wrong
patch can bring an input that shows it, a script with its name such as ``off_by_one.py``, and a
wrong answer to a Harbor task ``off_by_one.show.sh``, which prints what the answer left. And
:data:`WORDS` can say what is wrong with it.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path, PurePosixPath

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from deepgym.harbor.environment import HarborEnvironment
from deepgym.models import Environment, MultiTurnEnvironment
from deepgym.qa.control_files import SHOWS, WITH_INPUT, input_beside

_RIGHT = re.compile(r'right([_-]\d+([_-].*)?)?')
"""What an answer that is meant as right is named. Another name that begins so is refused: taken for
right, a wrong answer would earn its full marks without a word, and taken for wrong, a right one
would lose them so."""


WORDS = 'answers.json'
"""The file with what the authors say of their answers: a JSON object with a :class:`Said` for the
name of each, with or without its ending."""


class Said(BaseModel):
    """What its author says of an answer."""

    model_config = ConfigDict(frozen=True)

    way: str = ''
    """How a right one does it."""
    mistake: str = ''
    """What is wrong with it."""
    sentence: str = ''
    """The sentence of the task that it breaks."""
    by: str = ''
    """Who wrote the answer, such as the name of a model."""
    only_at: str = ''
    """The one mode that it may run in, such as ``e2b``. Empty if any will do."""


class Answer(BaseModel):
    """One answer, and what its author means it to be."""

    model_config = ConfigDict(frozen=True)

    name: str
    """Its folder and its file, such as ``mine/off_by_one.diff``."""
    path: Path
    text: str
    input: str = ''
    """The script that shows the mistake of a wrong one (see
    :func:`~deepgym.qa.control_files.input_beside`): for a patch it runs at the top of the code, and
    for a script on the machine where that has run."""
    said: Said = Said()

    @property
    def right(self) -> bool:
        """Whether its author means it as right."""
        return meant_right(self.name)


def meant_right(name: str) -> bool:
    return _RIGHT.fullmatch(PurePosixPath(name).stem) is not None


def answer_suffix(env: Environment | MultiTurnEnvironment) -> str:
    """How the file of an answer to *env* ends, as that of its reference does. An answer to a Harbor
    task is a script, as its ``solution/solve.sh`` is.

    Raises:
        ValueError: If a file cannot hold an answer to *env*.
    """
    if isinstance(env, HarborEnvironment):
        if not env.harbor_task.solution:
            why = 'a Harbor task needs a solution/solve.sh for that'
            raise ValueError(f'{env.name} takes no answers from a folder: {why}')
        return '.sh'
    path = env.reference_solution_path if isinstance(env, Environment) else None
    if path is None:
        raise ValueError(
            f'{env.name} takes no answers from a folder: they need an environment that grades a '
            'single answer and has a reference solution, which shows the form of one'
        )
    return path.suffix


def called(
    env: Environment | MultiTurnEnvironment, name: str | None
) -> Environment | MultiTurnEnvironment:
    """*env* under another *name*, as in a copy of its folder."""
    names: dict[str, object] = {'name': name}
    if isinstance(env, HarborEnvironment):  # Its task goes by the name of the folder too.
        names['harbor_task'] = env.harbor_task.model_copy(update={'name': name or 'task'})
    return env.model_copy(update=names)


def answers_in(folder: Path, suffix: str) -> list[Path]:
    """The files of the answers in *folder*, by name: those that end with *suffix*, but for one that
    shows a mistake, also if the answer with that is missing."""
    files = sorted(folder.glob(f'[!.]*{suffix}'))
    return [path for path in files if not path.name.endswith(SHOWS)]


def read_answers(folder: Path, suffix: str) -> list[Answer]:
    """The answers in *folder*, by name (see :func:`answers_in`).

    Raises:
        ValueError: If there is none, one cannot be read, or its name does not say how it is meant.
    """
    answers = []
    words = _words(folder / WORDS)
    for path in answers_in(folder, suffix):
        script = input_beside(path)
        shown = suffix in WITH_INPUT and not meant_right(path.name) and script.is_file()
        answer = Answer(
            name=f'{folder.name}/{path.name}',
            path=path,
            text=_read(path),
            input=_read(script) if shown else '',
            said=words.get(path.stem) or words.get(path.name) or Said(),
        )
        if path.stem.lower().startswith('right') and not answer.right:
            raise ValueError(
                f'{path} can be meant as right or as wrong. Name a right answer right, right_1, '
                'right_2_other_way and so on, and begin no other name with "right"'
            )
        answers.append(answer)
    if not answers:
        raise ValueError(f'{folder} holds no answer: a {suffix} file for each')
    return answers


def words_for_none(folder: Path, names: Iterable[str]) -> list[str]:
    """The names in :data:`WORDS` of *folder* that no answer has whose file is among *names*."""
    known = {form for name in names for form in (name, PurePosixPath(name).stem)}
    return [name for name in _words(folder / WORDS) if name not in known]


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding='utf-8')
    except (OSError, UnicodeDecodeError) as exc:
        why = exc.strerror if isinstance(exc, OSError) else 'it is not UTF-8 text'
        raise ValueError(f'{path} could not be read: {why}') from exc


def _words(path: Path) -> dict[str, Said]:
    if not path.is_file():
        return {}
    try:
        return TypeAdapter(dict[str, Said]).validate_json(_read(path))
    except ValidationError as exc:
        why = exc.errors()[0]['msg']
        raise ValueError(f'{path} does not hold what is wrong with each answer: {why}') from exc
