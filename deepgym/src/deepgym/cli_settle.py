"""``deepgym settle``: say what an answer is, where its author and the verifier disagree."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path, PurePosixPath

import deepgym
from deepgym.cli_answers import kept_answers
from deepgym.factory.approval import APPROVAL_FILE, folder_argument
from deepgym.models import CONTROLS_DIR
from deepgym.qa.answer_files import Answer
from deepgym.qa.control_files import read_controls
from deepgym.qa.settled import WORDS, Word, settle
from deepgym.registry import environment_dir

_FOLLOWS: dict[Word, str] = {
    'wrong': 'deepgym qa fails now as long as the verifier gives it full marks.',
    'right': 'deepgym qa fails now as long as the verifier gives it less than full marks.',
    'open': 'deepgym qa names it now and does not grade it.',
}


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('env', metavar='ENV', help='The environment, as for deepgym qa')
    parser.add_argument(
        'answer', metavar='ANSWER', help='As deepgym qa names it, such as mine/off_by_one.diff'
    )
    parser.add_argument(
        '--as',
        dest='word',
        required=True,
        choices=WORDS,
        help='wrong: it breaks the task. right: it does what the task says. open: by what the '
        'task says, nobody can tell',
    )
    parser.add_argument('--by', required=True, metavar='NAME', help='Who settles it')
    parser.add_argument('--why', required=True, metavar='TEXT', help='Why, in a sentence')


def run(args: argparse.Namespace, target: str | Path) -> None:
    """Make the answer of *args* a control of *target* and say what follows from it.

    Raises:
        ValueError: If no answer or more than one goes by that name, or *target* has no folder of
            its own.
    """
    env, answers = kept_answers(target)
    folder = target if isinstance(target, Path) else environment_dir(target)
    if folder is None:
        raise ValueError(f'{target} is built in code and has no folder for a control')
    if folder.resolve().is_relative_to(Path(deepgym.__file__).resolve().parent):
        raise ValueError(f'{target} is a part of DeepGym. Copy its folder first: {folder}')
    if not isinstance(target, Path):
        folder = folder.resolve()  # A registered folder is a link. Name the person's own.
    # Whoever gets the environment has no kept answers, but what was settled he can settle again.
    controls = read_controls(folder)[0]
    settled = [
        Answer(name=c.label, path=folder / CONTROLS_DIR / c.label, text=c.answer)
        for c in controls
        if c.settled
    ]
    answer = _named(args.answer, [*answers, *settled], env.name)
    if answer not in answers:
        # Named as a control, it is the kept answer all the same, which may have an input.
        answer = next((kept for kept in answers if kept.text == answer.text), answer)
    path = settle(folder, answer, env.task, args.word, args.by, args.why)
    beside = ''
    if answer.input or any(c.input for c in controls if c.answer == answer.text):
        # One from an earlier word stays there too. An answer that is right has none.
        shown = path.with_suffix('.py').is_file()
        beside = ', with its input beside it' if shown else ', without the input that it had'
    print(f'{answer.name} is settled as {args.word}: {path}{beside}')
    print(_FOLLOWS[args.word])
    if (folder / APPROVAL_FILE).exists():
        print(
            f'{APPROVAL_FILE} does not fit the environment any more. Delete it and approve again.'
        )
    asked = folder_argument(target) if isinstance(target, Path) else target
    print(f'Next: deepgym qa {asked}')


def _named(name: str, answers: Sequence[Answer], env: str) -> Answer:
    """The one of *answers* that goes by *name*, with or without its folder and its ending."""
    files = {answer.name: PurePosixPath(answer.name) for answer in answers}
    fitting = [a for a in answers if name in (a.name, files[a.name].name, files[a.name].stem)]
    if len(fitting) == 1:
        return fitting[0]
    if fitting:
        raise ValueError(f'{name} can be {" or ".join(answer.name for answer in fitting)}')
    if not answers:
        raise ValueError(f'{env} has no answers to settle. deepgym qa takes some with --answers')
    raise ValueError(f'{env} has no answer {name}. There are: {", ".join(files)}')
