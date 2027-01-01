"""The last lines of a build: its verdict, why, and the one command that comes next."""

from __future__ import annotations

import os
import shlex
import shutil
from pathlib import Path

from deepgym.console.job_agents import misfit
from deepgym.factory.build_again import again, why_not
from deepgym.factory.build_record import BuildRecord
from deepgym.factory.builder_gate import EVIDENCE_CHECK
from deepgym.models import CONTROLS_DIR, REFERENCE_ACTIONS, MultiTurnEnvironment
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
SECOND_AI = (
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
            return f'Next: {again(record)}'
        check = ', check the repaired copy' if record.repair else ''
        # While the build is open, its gate has just failed to run, and the line above says why.
        once = ', once that works' if record.status == 'running' else ''
        return f'Next{once}{check}: {qa_command(gym, record.mode)}'
    if report.passed:
        ran, reasons = len(report.ran), Path(gym, EQUIVALENT_FILE)
        excused = f', and the reasons in {shlex.quote(str(reasons))}' if reasons.is_file() else ''
        command = qa_command(gym, record.mode)
        passed = f'Gate passed: {report.environment}, {ran} checks passed. '
        if record.repair:
            return f'{passed}{_after_repair(record.source, gym, command, excused)}'
        return (
            f'{passed}That is no approval yet: '
            'a grader that checks only a sum, a count or a set of keys can still pass.\n'
            f'{_up_to_approval(gym, record.mode, command, excused)}'
        )
    # The table above holds every check, and its details name each wrong answer.
    stopped = next(check for check in report.checks if check.status == report.status)
    session_code = _grades_session_code(gym)
    if session_code:
        mode = 'e2b'
    else:
        mode = record.mode if judge_stays_offline(record.mode) else 'docker'
    qa = qa_command(gym, mode)
    if stopped.name in _CHECK_ONLY:
        qa = f'{shlex.join(["deepgym", "check", gym, "--mode", mode])} && {qa}'
    kept = f' {_kept(record)}\n{_READ_FIRST}' if record.repair else '\n'
    if report.status == 'fail':
        held = CHECK_WORDS.get(stopped.name, stopped.details)
        first = _NOT_THE_GYM.get(stopped.name, 'correct the gym')
        follows = f'{first}, then run {qa}'
        if record.repair:
            by_hand = 'Or correct the repaired copy yourself until this passes'
            follows = f'{again(record)}\n{by_hand}: {qa}'
        return (
            f'Gate failed: {report.environment}. This does not hold: {held} ({stopped.name}, '
            f'details above).{kept}Next: {follows}'
        )
    if session_code and record.mode != mode:
        because, first = 'A multi-turn gym whose solver writes code needs --mode e2b.', ''
    else:
        because = why(stopped)
        first = _FIRST.get(stopped.name, '')
    return f'Gate inconclusive: {report.environment}. {because}{kept}Next: {first}{qa}'


def go_on_command(record: BuildRecord, directory: Path | None = None) -> str:
    """The command that goes on with the build *record*, which has no verdict: it checks the gym if
    there is one, or else lets the agent go on. '' if the build can only start again. *directory*
    is that of :func:`~deepgym.factory.build_again.why_not`."""
    if record.gym_path:
        return qa_command(record.gym_path, record.mode)
    return '' if why_not(record, directory) else again(record, directory)


def after_a_stop(record: BuildRecord) -> str:
    """How to go on later with the stopped build *record*, '' if it can only start again."""
    command, goal = go_on_command(record), 'go on with this build'
    if record.gym_path:
        goal = 'check the repaired copy' if record.repair else 'check its gym'
    return command and f'To {goal} later: {command}'


def unchecked(record: BuildRecord, gym: str) -> str:
    """The last lines of the build *record* whose *gym* could not be checked at all."""
    if record.repair:  # It can still hold what no repair may change.
        return f'{_kept(record)}\nNext: {again(record)}'
    return f'Next: correct the gym, then run {qa_command(gym, record.mode)}'


def _kept(record: BuildRecord) -> str:
    return f'Your gym is as it was: {record.source}'


def _up_to_approval(gym: str, mode: str, command: str, excused: str) -> str:
    """What to do with the gym in *gym*, in the order of doing. Whoever knows its grader no longer
    sees what it misses, so their own answers come first, or those of a second AI if that can run
    here. With *mode* local, scoring them runs the grader as the person, who reads it before that.
    *command* is its QA, and *excused* names the reasons for the mutants that do not count."""
    verifier = shlex.quote(f'{gym}/verifier.py')
    approve = f'approve the gym: {command} --approve --by "YOUR NAME"'
    approve += f'\nTo see it in the DeepGym UI: {shlex.join(["deepgym", "register", gym])}'
    own, place = 'answers of your own, right and wrong ones', ', into a folder'
    score = f'{command} --answers FOLDER\n'
    if any(Path(gym).glob('reference_solution.*')):
        if _second_ai_can_try(gym):
            score += f'Or let Claude Code write them, {SECOND_AI}: {command} --second-ai claude\n'
        score += f'Then {_try_it(gym, mode, "openai-completion")}'
    elif session := _session(gym):
        own, place, score = f'answers of your own, {as_controls(gym)}', '', f'{command}\n'
        if not misfit(gym, session, 'openai-tool'):
            sandbox = 'docker' if mode == 'local' else mode  # The model's commands need one.
            score += f'Then {_try_it(gym, sandbox, "openai-tool")}'
    else:
        return f'Next: read {verifier}{excused}, and {approve}'
    if mode == 'local':
        return (
            f'Next, before you open the grader: write {own}{place}.\n'
            f'Then read {verifier}{excused}, since --mode local runs the grader on your own '
            'machine as you.\n'
            f'Then score your answers: {score}Then {approve}'
        )
    return (
        f'Next, before you open the grader: try it with {own}: {score}'
        f'Then read {verifier}{excused}, and {approve}'
    )


def as_controls(gym: str | Path) -> str:
    """How a person writes answers of their own to the multi-turn *gym*, and where: it takes them as
    its controls alone."""
    places = (REFERENCE_ACTIONS, f'{CONTROLS_DIR}/must_fail/', f'{CONTROLS_DIR}/must_pass/')
    form, wrong, right = (shlex.quote(f'{gym}/{place}') for place in places)
    kinds = f'wrong ones in {wrong} and right ones in {right}'
    return f'each as a JSON list of actions like {form}, {kinds}'


def _try_it(gym: str, mode: str, by_key: str) -> str:
    """How to see whether the gym in *gym* is too easy: with the Claude Code that is here, or else
    with an API key and the agent *by_key*."""
    # At its highest effort a model can take many minutes and never finish an answer.
    whom, asked = (
        'the Claude Code you already have',
        ['claude-code', '--model', 'opus', '--effort', 'high'],
    )
    if shutil.which('claude') is None:
        whom, asked = (
            'a model, asked with your OPENAI_API_KEY,',
            [by_key, '--model', 'MODEL'],
        )
    elif os.environ.get('ANTHROPIC_API_KEY'):  # Claude Code takes it before its login.
        whom += ', billed to your ANTHROPIC_API_KEY,'
    command = ['deepgym', 'screen', gym, '--agent', *asked, '--attempts', '3', '--mode', mode]
    allowed = ['--allow-local-exec'] if mode == 'local' else []
    return (
        f'let {whom} try it three times, to see if it is too easy: '
        f'{shlex.join([*command, *allowed])}\n'
    )


def _after_repair(own: str, gym: str, command: str, excused: str) -> str:
    """What to do with the repaired *gym*, in the order of doing, until it has taken the place of
    the person's *own*. They know the grader by now, so nothing here comes before its reading.
    *command* is its QA, and *excused* names the reasons for the mutants that do not count."""
    more = ''
    if _second_ai_can_try(gym):
        look = 'Let Claude Code look for holes that nobody has found yet'
        more = f'{look}, {SECOND_AI}: {command} --second-ai claude\n'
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


def _session(gym: str) -> MultiTurnEnvironment | None:
    """The multi-turn gym in *gym*. None if that takes a single answer, or can't be loaded: the
    gate's table says what is wrong with it."""
    try:
        env = load_environment_dir(Path(gym))
    except (OSError, ValueError):
        return None
    return env if isinstance(env, MultiTurnEnvironment) else None


def _grades_session_code(gym: str) -> bool:
    """Whether the solver of the multi-turn gym in *gym* writes code. Only E2B has what grading
    it takes: a judge that stays offline, and a user of its own for the code."""
    env = _session(gym)
    return env is not None and coding_episode(env)


def why(check: QACheck) -> str:
    """Why the *check* failed or could not decide, as a sentence, which needs no name of a check if
    it says what to do."""
    said = f'{(check.reason or first_line(check.details)).rstrip(".")}.'
    return said[0].upper() + said[1:] if check.name in _FIRST else f'{check.name}: {said}'


def qa_command(gym: str, mode: str) -> str:
    """The command that runs on the gym folder *gym* what the gate of a build ran."""
    return shlex.join(['deepgym', 'qa', gym, '--mutants', '--mode', mode])


def without_gym(record: BuildRecord, last_words: str) -> str:
    """The last lines of the build *record* whose session ended by itself without a gym: what the
    agent said last, if a headless one did, and what comes before it goes on or starts again."""
    said = f'The agent said last: {last_words}\n' if last_words else ''
    return (
        f'{said}Next: if the agent gave a reason, settle that first, or the build ends there '
        f'again. Where a missing package has to go: {_PACKAGES_PAGE}\nThen: {again(record)}'
    )
