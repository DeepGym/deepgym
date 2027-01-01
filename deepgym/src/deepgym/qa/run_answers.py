"""What a model answered in a run that left a trace, as ``deepgym screen``, a job in the UI and
``dg.trace`` do, for a person who settles it (see :mod:`deepgym.qa.settled`)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import Literal, get_args

from deepgym.models import (
    CONTROLS_DIR,
    REFERENCE_ACTIONS,
    Action,
    Environment,
    MultiTurnEnvironment,
    ShellActionType,
)
from deepgym.qa.answer_files import Answer, Said, answer_suffix, called
from deepgym.qa.checks import solved
from deepgym.qa.control_files import read_controls
from deepgym.redaction import MARK, redactor
from deepgym.registry import actions_text, parse_actions
from deepgym.sandboxes import MODES
from deepgym.session import _signals_done
from deepgym.traces import TRACE_READ_ERRORS, Trace, TraceStep, load_trace, traces_dir
from deepgym.traces.schema import sha256_text, sha256_with_each_word

SHOWN = 8
"""With so many letters of its number the UI names a run."""
_NUMBER = rf'[0-9a-f]{{{SHOWN},32}}'
"""The number of a run, or how it begins."""
_BY_A_MODEL = re.compile(r', written by.* in run(.*) with --mode(.*?)\): ')
"""In the first line of a control: who wrote an answer that :func:`run_answer` gave, and where. It
is such an answer also if somebody has changed the number or the mode there."""


class RunAnswer(Answer):
    """The answer that a model gave in a run."""

    number: str
    """That of the run, as the UI shows it."""
    mode: str
    """Where the run was, if a printed command can say so (see :func:`_to_print`)."""
    changed: Literal['', 'gym', 'task']
    """What of the gym is not as it was then: the task itself, or only something else."""
    full_marks: bool | None
    """Whether it got full marks. None if nobody knows what it gets now: the gym has changed, or the
    run has no verdict."""


def find_run(name: str) -> Path | None:
    """The trace of the run whose number is *name*, or begins so. None if *name* can be no number.

    Raises:
        ValueError: If there is none, or more than one.
    """
    if not re.fullmatch(_NUMBER, name):
        return None
    begin = sorted(traces_dir().glob(f'{name}*.jsonl'))
    found = [path for path in begin if re.fullmatch(_NUMBER, path.stem)]
    if len(found) > 1:
        raise ValueError(f'{name} can be run {" or ".join(path.stem for path in found)}')
    if not found:
        raise ValueError(f'no run in {traces_dir()} has the number {name}, nor one that begins so')
    return found[0]


def run_answer(path: Path, env: Environment | MultiTurnEnvironment) -> RunAnswer:
    """The answer in the run at *env* that left the trace *path*.

    Raises:
        ValueError: If the run was at another environment, or has no answer that QA could grade as
            the run was graded.
    """
    number, session = path.stem[:SHOWN], isinstance(env, MultiTurnEnvironment)
    if session and env.reference_actions is None:
        raise ValueError(
            f'run {number} cannot be played again: {env.name} has no {REFERENCE_ACTIONS}'
        )
    if session and env.desktop:
        raise ValueError(
            f'run {number} was on a desktop, and QA would click there without the pauses that the '
            'model made'
        )
    suffix = '.json' if session else answer_suffix(env)
    try:
        trace = load_trace(path)
    except TRACE_READ_ERRORS as exc:
        raise ValueError(f'run {number} could not be read: {exc}') from exc
    try:
        changed = _changed(trace, env)
        text = _played(trace, env) if session else _replied(trace)
    except ValueError as exc:
        raise ValueError(f'run {number} {exc}') from exc
    agent = trace.provenance.agent
    # A reply names the model that an alias such as opus stood for.
    who = agent.served_models[0] if len(agent.served_models) == 1 else agent.model or agent.name
    known = trace.result is not None and trace.result.has_verdict and not changed
    return RunAnswer(
        name=f'run_{number}{suffix}',
        path=path,
        text=text,
        said=Said(by=f'{who} in run {path.stem} with --mode {trace.provenance.provider}'),
        number=number,
        mode=_to_print(path.stem, trace.provenance.provider),
        changed=changed,
        full_marks=solved(trace.result) if known else None,
    )


def looks_secret(text: str) -> bool:
    """Whether *text* holds something that a trace hides in a message."""
    return redactor(())([text]) != [text]


def commands_of_a_model(folder: Path) -> tuple[Path, str] | None:
    """The first control of the environment in *folder* that is the run of a model with commands in
    it, and where that was (see :func:`_to_print`). QA gives them once more, and in local mode
    nothing keeps them from this machine."""
    with suppress(ValueError):  # QA says what it cannot read there, and runs none of them.
        for control in read_controls(folder)[0]:
            run = _BY_A_MODEL.search(control.settled or '')
            if run and control.kind != 'open' and _has_commands(control.answer):
                where = _to_print(*map(str.strip, run.groups()))
                return folder / CONTROLS_DIR / control.label, where
    return None


def _to_print(number: str, mode: str) -> str:
    """*mode*, for a command that DeepGym prints for somebody to run. Nothing if there is no such
    mode, as a control or a trace from somebody else can hold any text, nor for local if the run
    with this *number* was not on this machine: nobody has let its commands run here yet."""
    here = re.fullmatch(_NUMBER, number) and (traces_dir() / f'{number}.jsonl').is_file()
    return mode if mode in MODES and (here or mode != 'local') else ''


def _has_commands(answer: str) -> bool:
    try:
        actions = parse_actions(answer)
    except ValueError:
        return False  # It is no session, or has a slip in it, and QA plays neither.
    return any(action.action_type in get_args(ShellActionType) for action in actions)


def _changed(trace: Trace, env: Environment | MultiTurnEnvironment) -> Literal['', 'gym', 'task']:
    """What of *env* is not as it was in *trace*. Its name makes no difference, nor does the word
    for its difficulty, which a person writes in once it is measured."""
    was = trace.provenance.env
    same = sha256_with_each_word(called(env, was.name))
    if any(was.environment_sha256 in hashes for hashes in same):
        return ''
    if was.task_sha256 == sha256_text(env.task):
        return 'gym'
    if was.name and was.name.rpartition('/')[2] != env.name.rpartition('/')[2]:
        raise ValueError(f'was at {was.name}, not at {env.name}')
    return 'task'


def _replied(trace: Trace) -> str:
    """The one answer in *trace*, as it was graded."""
    graded = [step.action for step in trace.steps if step.applied]
    _refuse_cli(graded)
    if len(graded) != 1:
        raise ValueError('has no whole answer: the model gave none, or a limit cut it off')
    if '\r' in graded[0].content:  # Read as text, a file has none.
        raise ValueError(
            'has an answer with a carriage return in it, as Windows ends its lines, and a control '
            'would lose that'
        )
    return graded[0].content


def _played(trace: Trace, env: MultiTurnEnvironment) -> str:
    """What the model did in the session of *trace*, as QA plays a control."""
    did = [step for step in trace.steps if step.applied and step.action.action_type != 'done']
    actions, reply = [step.action for step in did], trace.final_reply or ''
    _refuse_cli(actions)
    if trace.provenance.env.variant:
        raise ValueError('was at another variant than the first, which QA plays its controls at')
    verdict = trace.result if trace.result and trace.result.has_verdict else None
    if verdict is None or verdict.truncated or trace.error:
        raise ValueError('has no whole answer: a limit or an error ended it')
    if MARK.casefold() in reply.casefold():  # An app's credential has the same mark in small.
        raise ValueError('ended with a reply of which the trace hides a part')
    if env.max_steps is not None and len(actions) + bool(reply) > env.max_steps:
        raise ValueError(
            f'took {len(actions)} steps, and {env.name} allows {env.max_steps} (max_steps)'
        )
    if any(map(_says_done, did if reply else did[:-1])):
        raise ValueError('cannot be played again: it prints a line DONE, which would end it there')
    return actions_text([*actions, Action(action_type='done', content=reply)])


def _refuse_cli(actions: Sequence[Action]) -> None:
    if any(action.action_type == 'cli' for action in actions):
        raise ValueError('was that of an agent inside the sandbox, which leaves no answer to keep')


def _says_done(step: TraceStep) -> bool:
    """Whether the output of *step* ends the session of whoever does not say so itself."""
    return step.exit_code is not None and _signals_done(step.observation.content)
