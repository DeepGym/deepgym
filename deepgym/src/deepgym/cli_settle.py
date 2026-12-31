"""``deepgym settle``: say what an answer is, where its author and the verifier disagree."""

from __future__ import annotations

import argparse
import shutil
from collections.abc import Sequence
from pathlib import Path, PurePosixPath

import deepgym
from deepgym.cli_answers import kept_answers
from deepgym.cli_marks import settled_again
from deepgym.cli_mode import build_of
from deepgym.factory.approval import APPROVAL_FILE, folder_argument
from deepgym.harbor.environment import HarborEnvironment
from deepgym.models import CONTROLS_DIR
from deepgym.qa.answer_files import Answer
from deepgym.qa.control_files import input_beside, read_controls
from deepgym.qa.settled import WORDS, Word, check_word, settle, word_on
from deepgym.registry import environment_dir

_FOLLOWS: dict[Word, str] = {
    'wrong': 'deepgym qa fails as long as the verifier gives such an answer full marks.',
    'right': 'deepgym qa fails as long as the verifier gives such an answer less than full marks.',
    'open': 'deepgym qa names such an answer and does not grade it.',
}
_REPAIR = {
    'wrong': 'add a test for the mistake that gets through',
    'right': 'repair the test that refuses a right answer',
}


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('env', metavar='ENV', help='The environment, as for deepgym qa')
    parser.add_argument(
        'answers',
        nargs='+',
        metavar='ANSWER',
        help='As deepgym qa names it, such as mine/off_by_one.diff. All that you name get the same '
        'word and reason',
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
    """Make each answer that *args* name a control of *target*, and say what follows from it.

    Raises:
        ValueError: If no answer or more than one goes by one of the names, or *target* has no
            folder of its own.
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
    # All are looked up first: with a slip in one of them, nothing is settled yet.
    try:
        chosen = [_named(name, [*answers, *settled], env.name) for name in args.answers]
        check_word(chosen, args.by, args.why)
    except ValueError as exc:
        raise ValueError(f'{exc}. Nothing was settled') from exc
    said = {answer.text: word_on(answer.text, env.task, controls) for answer in chosen}
    again = [t for t, had in said.items() if had and not had.outdated and had.word == args.word]
    for answer in chosen:
        if answer not in answers:
            # Named as a control, it is the kept answer all the same, which may have an input.
            answer = next((kept for kept in answers if kept.text == answer.text), answer)
        path = settle(folder, answer, env.task, args.word, args.by, args.why)
        beside = ''
        if answer.input or any(c.input for c in controls if c.answer == answer.text):
            # One from an earlier word stays there too. An answer that is right has none.
            its, shown = 'input' if path.suffix == '.diff' else '.show.sh', input_beside(path)
            beside = f', with its {its} beside it'
            if not shown.is_file():
                beside = f', without the {its} that it had'
        print(f'{answer.name} is settled as {args.word}: {path}{beside}')
    settled_again(target, again)
    print(_FOLLOWS[args.word])
    if (folder / APPROVAL_FILE).exists():
        print(
            f'{APPROVAL_FILE} does not fit the environment any more. Delete it and approve again.'
        )
    asked = folder_argument(target) if isinstance(target, Path) else target
    built = build_of(folder)
    if isinstance(env, HarborEnvironment):
        asked += ' --mode e2b'  # Local mode grades none of them, and Docker only a few.
    elif built and built.mode != 'local':  # QA is local unless told otherwise.
        asked += f' --mode {built.mode}'
    print(f'Next: deepgym qa {asked}')
    if args.word == 'open' or all(answer.right != (args.word == 'right') for answer in chosen):
        return
    # Its author was right about it, so the verifier is not, unless it has been repaired since.
    print(f'If that fails, {_REPAIR[args.word]}, and run QA again.')
    if shutil.which('claude') and not isinstance(env, HarborEnvironment):
        repair = f'deepgym build --repair {folder_argument(folder)} --agent claude --headless'
        if built:  # A repair runs in Docker unless told otherwise, which may not be here.
            repair = ' '.join([repair, *built.where])
        print(
            'Or let Claude Code repair a copy, which took us 8 to 43 minutes. Its model provider '
            f'gets the gym for this, with its verifier: {repair}'
        )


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
