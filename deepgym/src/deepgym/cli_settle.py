"""``deepgym settle``: say what an answer is, where its author and the verifier disagree, or where a
model gave one in a run that a person has read."""

from __future__ import annotations

import argparse
import shutil
from collections.abc import Iterator, Sequence
from contextlib import suppress
from pathlib import Path, PurePosixPath

import deepgym
from deepgym.cli_answers import kept_answers, loaded
from deepgym.cli_marks import settled_again
from deepgym.cli_mode import build_of, where_for_qa
from deepgym.exceptions import DeepGymError
from deepgym.factory.approval import APPROVAL_FILE, folder_argument, gym_argument
from deepgym.harbor.environment import HarborEnvironment
from deepgym.models import CONTROLS_DIR, SCORE_TOLERANCE, Environment, MultiTurnEnvironment
from deepgym.qa.answer_files import Answer
from deepgym.qa.control_files import input_beside, read_controls
from deepgym.qa.run_answers import RunAnswer, find_run, looks_secret, run_answer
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
_CLEARER = (
    'Or make the task clear where it can be read in two ways, as long as nobody has trained on the '
    'gym, and settle the answer again.'
)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('env', metavar='ENV', help='The environment, as for deepgym qa')
    parser.add_argument(
        'answers',
        nargs='+',
        metavar='ANSWER',
        help='As deepgym qa names it, such as mine/off_by_one.diff. The answer of a model in a run '
        'goes by the number of that, or by its first 8 letters, as the DeepGym UI shows them. All '
        'that you name get the same word and reason',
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
    folder = _own_folder(target)
    # Whoever gets the environment has no kept answers, but what was settled he can settle again.
    controls = read_controls(folder)[0]
    settled = [
        Answer(name=c.label, path=folder / CONTROLS_DIR / c.label, text=c.answer)
        for c in controls
        if c.settled
    ]
    # All are looked up first: with a slip in one of them, nothing is settled yet.
    try:
        chosen = [_named(name, [*answers, *settled], env) for name in args.answers]
        check_word(chosen, args.by, args.why)
    except ValueError as exc:
        raise ValueError(f'{exc}. Nothing was settled') from exc
    said = {answer.text: word_on(answer.text, env.task, controls) for answer in chosen}
    again = [t for t, had in said.items() if had and not had.outdated and had.word == args.word]
    for named in chosen:
        answer = named
        if named not in answers:
            # It is a known one all the same if that has its text: a kept one, which may have an
            # input, a control, or what another run gave.
            known = (*answers, *settled, *chosen)
            answer = next(one for one in known if one.text == named.text)
        path = settle(folder, answer, env.task, args.word, args.by, args.why)
        beside = ''
        if answer.input or any(c.input for c in controls if c.answer == answer.text):
            # One from an earlier word stays there too. An answer that is right has none.
            its, shown = 'input' if path.suffix == '.diff' else '.show.sh', input_beside(path)
            beside = f', with its {its} beside it'
            if not shown.is_file():
                beside = f', without the {its} that it had'
        print(f'{named.name} is settled as {args.word}: {path}{beside}')
        if isinstance(named, RunAnswer):
            for line in _to_know(named, path):
                print(line)
    settled_again(target, again)
    print(_FOLLOWS[args.word])
    if (folder / APPROVAL_FILE).exists():
        print(
            f'{APPROVAL_FILE} does not fit the environment any more. Delete it and approve again.'
        )
    for line in _what_next(args.word, chosen, env, target, folder):
        print(line)


def how_to_settle(rows: Sequence[dict]) -> str | None:
    """Say how a person settles a model's answer that got less than full marks in the *rows* of a
    screen, if they find it right. None if no such answer is one to a gym of their own."""
    for row in rows:
        gym = Path(row['task_id'])
        target = gym if gym.is_absolute() else row['task_id']
        less = [
            attempt['trace_id']
            for attempt in row['attempts']
            if attempt['score'] is not None
            and attempt['score'] < 1 - SCORE_TOLERANCE
            and not (attempt['reason'] or attempt['truncated'])
        ]
        with suppress(ValueError, OSError, DeepGymError):
            if less and (number := _first_to_settle(target, less)):
                return (
                    'If you find an answer right that got less than full marks, settle it. For the '
                    f'first one: deepgym settle {gym_argument(target)} {number} --as right '
                    '--by NAME --why TEXT'
                )
    return None


def _first_to_settle(target: str | Path, runs: Sequence[str]) -> str | None:
    """The short number of the first of the *runs* at *target* whose answer a person can settle."""
    _own_folder(target)
    env = loaded(target)
    for number in runs:
        with suppress(ValueError):
            if path := find_run(number):
                return run_answer(path, env).number
    return None


def _own_folder(target: str | Path) -> Path:
    """The folder of *target* that a person can put a control into.

    Raises:
        ValueError: If it has none.
    """
    folder = target if isinstance(target, Path) else environment_dir(target)
    if folder is None:
        raise ValueError(f'{target} is built in code and has no folder for a control')
    if folder.resolve().is_relative_to(Path(deepgym.__file__).resolve().parent):
        raise ValueError(f'{target} is a part of DeepGym. Copy its folder first: {folder}')
    # A registered folder is a link. Name the person's own.
    return folder if isinstance(target, Path) else folder.resolve()


def _to_know(run: RunAnswer, control: Path) -> Iterator[str]:
    """What a person should know who has made the answer of *run* a *control*."""
    if run.changed == 'task':
        yield (
            f'The task has changed since run {run.number}: your word counts for the task as it is '
            'now.'
        )
    elif run.changed:
        yield (
            f'The gym has changed since run {run.number}, so its score says nothing about the gym '
            'as it is now.'
        )
    if looks_secret(run.text):
        yield f'Something in {control} looks like a secret, take it out before you hand the gym on.'


def _what_next(
    word: Word,
    chosen: Sequence[Answer],
    env: Environment | MultiTurnEnvironment,
    target: str | Path,
    folder: Path,
) -> Iterator[str]:
    """What is left to do for *target*, whose *chosen* answers are settled as *word* now."""
    runs = [answer for answer in chosen if isinstance(answer, RunAnswer)]
    # QA has what it needs there where a run was, and no model's commands run on this machine.
    where = next((['--mode', run.mode] for run in runs if run.mode not in ('', 'local')), None)
    command = ' '.join(['deepgym qa', gym_argument(target), *(where or where_for_qa(folder))])
    if word == 'open' or not any(_is_against(word, answer) for answer in chosen):
        yield f'Next: {command}'
        return
    if graded := [run.number for run in runs if run.full_marks is (word == 'wrong')]:
        yield (
            f'The verifier did so in run {graded[0]}, and the gym has not changed since. So '
            f'{_REPAIR[word]}, then: {command}'
        )
    else:
        yield f'Next: {command}'
        yield f'If that fails, {_REPAIR[word]}, and run QA again.'
    if word == 'right':
        yield _CLEARER
    single = isinstance(env, Environment) and not isinstance(env, HarborEnvironment)
    if shutil.which('claude') and single:
        built = build_of(folder)
        # A repair runs in Docker unless told otherwise, which may not be here.
        elsewhere = built.where if built else where or []
        repair = ['deepgym build --repair', folder_argument(folder), '--agent claude --headless']
        yield (
            'Or let Claude Code repair a copy, which took us 8 to 43 minutes. Its model provider '
            f'gets the gym for this, with its verifier: {" ".join([*repair, *elsewhere])}'
        )


def _is_against(word: Word, answer: Answer) -> bool:
    """Whether *word* is against the verifier, which has graded *answer*, unless it has been
    repaired since. Where nobody knows how it graded that, it may be."""
    if isinstance(answer, RunAnswer):
        return answer.full_marks is not (word == 'right')
    return answer.right == (word == 'right')  # As its author said, and the verifier did not.


def _named(name: str, answers: Sequence[Answer], env: Environment | MultiTurnEnvironment) -> Answer:
    """The one of *answers* that goes by *name*, with or without its folder and its ending, or else
    that of the run with this number."""
    files = {answer.name: PurePosixPath(answer.name) for answer in answers}
    fitting = [a for a in answers if name in (a.name, files[a.name].name, files[a.name].stem)]
    if len(fitting) == 1:
        return fitting[0]
    if fitting:
        raise ValueError(f'{name} can be {" or ".join(answer.name for answer in fitting)}')
    if run := find_run(name):
        return run_answer(run, env)
    if not answers:
        raise ValueError(
            f'{env.name} has no answers to settle. deepgym qa takes some with --answers, and that '
            'of a model goes by the number of its run, or by the first 8 letters of it'
        )
    raise ValueError(f'{env.name} has no answer {name}. There are: {", ".join(files)}')
