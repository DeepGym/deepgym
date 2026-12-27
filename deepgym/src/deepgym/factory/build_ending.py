"""The last lines of a build: its verdict, why, and the one command that comes next."""

from __future__ import annotations

import shlex
import shutil
from pathlib import Path

from deepgym.factory.build_record import BuildRecord
from deepgym.factory.builder_gate import EVIDENCE_CHECK
from deepgym.models import MultiTurnEnvironment
from deepgym.qa.episode_mutants import coding_episode
from deepgym.qa.equivalent import EQUIVALENT_FILE
from deepgym.qa.evidence import first_line
from deepgym.qa.mutants import judge_stays_offline
from deepgym.qa.report import CHECK_WORDS, HIDDEN_CHECK, PACKAGES_CHECK, QACheck
from deepgym.qa.unchanged import UNCHANGED_CHECK
from deepgym.registry import load_environment_dir

_FIRST = {EVIDENCE_CHECK: 'add that, then run ', UNCHANGED_CHECK: 'change that, then run '}
"""What comes before the same command again, by the check that could not decide."""
_NOT_THE_GYM = {HIDDEN_CHECK: 'take that away there', PACKAGES_CHECK: 'install it there'}
"""What to do about a check that the place failed where the gym ran, and not the gym."""
_READ_FIRST = (
    'First read what the agent said last. Where the task leaves something open, only you can '
    'decide it.\n'
)
"""What a repair leaves to its person before all else, since its agent names what it met."""
_SECOND_AI = (
    'in ten minutes to an hour. Its model provider gets the task, the files under repo/ and the fix'
)
"""What it takes to let a second AI write answers, and what that sends."""
_CHECK_ONLY = frozenset({'files', 'metadata', 'verifier_source', 'protocol'})
"""The checks of the gate that ``deepgym check`` makes too, and ``deepgym qa`` alone does not."""
_PACKAGES_PAGE = (
    'https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/authoring/'
    'build-with-an-agent.md#packages-that-your-code-needs'
)


def ending(record: BuildRecord) -> str:
    """The last lines of the build *record*: its verdict and why, if the gate gave one, and the
    command that comes next."""
    report, gym = record.report, record.gym_path or ''
    if report is None:
        if not gym:
            return f'Next: {_again(record)}'
        follows = _again(record) if record.repair else qa_command(gym, record.mode)
        return f'Next, once that works: {follows}'
    if report.passed:
        ran, reasons = len(report.ran), Path(gym, EQUIVALENT_FILE)
        excused = f', and the reasons in {shlex.quote(str(reasons))}' if reasons.is_file() else ''
        verifier, command = shlex.quote(f'{gym}/verifier.py'), qa_command(gym, record.mode)
        passed = f'Gate passed: {report.environment}, {ran} checks passed. '
        if record.repair:
            return f'{passed}{_after_repair(record.source, gym, command, excused)}'
        return (
            f'{passed}That is no approval yet: '
            'a grader that checks only a sum, a count or a set of keys can still pass.\n'
            f'{_before_reading(gym, command)}read {verifier}{excused}, and approve the gym: '
            f'{command} --approve --by "YOUR NAME"'
        )
    # The table above holds every check, and its details name each wrong answer.
    stopped = next(check for check in report.checks if check.status == report.status)
    session_code = _grades_session_code(gym)
    if session_code:
        mode = 'e2b'
    else:
        mode = record.mode if judge_stays_offline(record.mode) else 'docker'
    again = qa_command(gym, mode)
    if stopped.name in _CHECK_ONLY:
        again = f'{shlex.join(["deepgym", "check", gym, "--mode", mode])} && {again}'
    kept = f' {_kept(record)}\n{_READ_FIRST}' if record.repair else '\n'
    if report.status == 'fail':
        held = CHECK_WORDS.get(stopped.name, stopped.details)
        first = _NOT_THE_GYM.get(stopped.name, 'correct the gym')
        follows = f'{first}, then run {again}'
        if record.repair:
            follows = (
                f'{_again(record)}\nOr correct {gym} yourself. deepgym qa can pass it even if a '
                'case is gone or the verifier breaks on an answer, so compare it with your gym: '
                f'{_what_changed(record.source, gym)}'
            )
        return (
            f'Gate failed: {report.environment}. This does not hold: {held} ({stopped.name}, '
            f'details above).{kept}Next: {follows}'
        )
    if session_code and record.mode != mode:
        why, first = 'A multi-turn gym whose solver writes code needs --mode e2b.', ''
    else:
        why = _why(stopped)
        first = _FIRST.get(stopped.name, '')
    return f'Gate inconclusive: {report.environment}. {why}{kept}Next: {first}{again}'


def unchecked(record: BuildRecord, gym: str) -> str:
    """The last lines of the build *record* whose *gym* could not be checked at all."""
    if record.repair:  # Its QA alone would not compare it with the person's own.
        return f'{_kept(record)}\nNext: {_again(record)}'
    return f'Next: correct the gym, then run {qa_command(gym, record.mode)}'


def _kept(record: BuildRecord) -> str:
    return f'Your gym is as it was: {record.source}'


def _before_reading(gym: str, command: str) -> str:
    """What to do with the gym in *gym* while its grader is unknown, up to the reading: try it with
    answers of one's own, or of a second AI if that can run here. A multi-turn gym takes none.
    *command* is its QA."""
    if not any(Path(gym).glob('reference_solution.*')):
        return 'Next: '
    steps = (
        'Next, before you open the grader: try it with answers of your own, right and wrong ones: '
        f'{command} --answers FOLDER\n'
    )
    if _second_ai_can_try(gym):
        steps += f'Or let Claude Code write them, {_SECOND_AI}: {command} --second-ai claude\n'
    return f'{steps}Then '


def _after_repair(own: str, gym: str, command: str, excused: str) -> str:
    """What to do with the repaired *gym*, in the order of doing, until it has taken the place of
    the person's *own*. They know the grader by now, so nothing here comes before its reading.
    *command* is its QA, and *excused* names the reasons for the mutants that do not count."""
    more = ''
    if _second_ai_can_try(gym):
        look = 'Let Claude Code look for holes that nobody has found yet'
        more = f'{look}, {_SECOND_AI}: {command} --second-ai claude\n'
    return (
        f'The repaired gym is {gym}, and your own is as it was: {own}\n{_READ_FIRST}'
        f'Then see what it changed: {_what_changed(own, gym)}\n{more}'
        f'If you agree with all of it{excused}, approve it: {command} --approve --by "YOUR NAME"\n'
        # With -f, since an approval that lies there already is read-only.
        f'Then copy it over your own: {shlex.join(["cp", "-Rf", f"{gym}/.", f"{own}/"])}'
    )


def _what_changed(own: str, gym: str) -> str:
    return shlex.join(['diff', '-r', own, gym])


def _second_ai_can_try(gym: str) -> bool:
    return Path(gym, 'reference_solution.diff').is_file() and shutil.which('claude') is not None


def _grades_session_code(gym: str) -> bool:
    """Whether the solver of the multi-turn gym in *gym* writes code. Only E2B has what grading
    it takes: a judge that stays offline, and a user of its own for the code."""
    try:
        env = load_environment_dir(Path(gym))
    except (OSError, ValueError):  # The gate's table says what is wrong with it.
        return False
    return isinstance(env, MultiTurnEnvironment) and coding_episode(env)


def _why(check: QACheck) -> str:
    """Why the *check* could not decide, as a sentence, which needs no name of a check if it says
    what to do."""
    why = f'{(check.reason or first_line(check.details)).rstrip(".")}.'
    return why[0].upper() + why[1:] if check.name in _FIRST else f'{check.name}: {why}'


def qa_command(gym: str, mode: str) -> str:
    """The command that runs on the gym folder *gym* what the gate of a build ran."""
    return shlex.join(['deepgym', 'qa', gym, '--mutants', '--mode', mode])


def without_gym(record: BuildRecord, last_words: str) -> str:
    """The last lines of the build *record* whose session ended by itself without a gym: what the
    agent said last, if a headless one did, and what comes before the same command again."""
    said = f'The agent said last: {last_words}\n' if last_words else ''
    return (
        f'{said}Next: if the agent gave a reason, settle that first, or the build ends there '
        f'again. Where a missing package has to go: {_PACKAGES_PAGE}\nThen: {_again(record)}'
    )


def _again(record: BuildRecord) -> str:
    """How to start the build *record* again."""
    if record.source_redacted:  # The record does not hold the source as it was typed.
        return 'run the same command again'
    # The person's own file, which they may have corrected since, and not the copy of its old words.
    again = record.model_copy(update={'request': record.request_file or record.request})
    return shlex.join(['deepgym', *again.arguments(headless=record.headless)])
