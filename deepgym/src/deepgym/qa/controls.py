"""Controls: answers an environment's author knows the verifier must pass or fail.

An env folder may ship must_pass, must_fail and must_zero controls. Each answer runs
as the reference does. A must_pass control must get full credit and a must_fail
control must score below full marks. Only must_zero controls test native shortcut
coverage. Each must earn zero within tolerance on every qualifying replay.
An answer in must_score/ must get the score that the name of its file begins with.
A run that got no verdict judged nothing, so it proves no control wrong and none right.
A control may start with a line ``# expect: TEXT``; every run's details,
or one of its cases' errors, must then contain TEXT, so a must_fail control that fails
for another reason (a typo in it, say) doesn't count. Before it may stand a line
``# settled by NAME on DATE: WHY``, a person's word on what the answer is. Both lines are
removed before the control runs.
An answer in open/ is one that the task leaves open: it is named, and never graded.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterator, Sequence
from itertools import islice
from pathlib import Path
from shlex import quote
from typing import TYPE_CHECKING

from deepgym.harbor.environment import HarborEnvironment
from deepgym.models import (
    CONTROLS_DIR,
    REFERENCE_ACTIONS,
    SCORE_TOLERANCE,
    Action,
    CaseResult,
    Environment,
    MultiTurnEnvironment,
    RunResult,
    Trajectory,
    of_harbor,
)
from deepgym.qa.baselines import (
    STARTING_RUNS,
    error_only,
    fault_kind,
    graded_difference,
    new_failures,
    settled_baseline,
    shortcut_baseline,
    unsettled,
    varying,
)
from deepgym.qa.checks import (
    _summary,
    and_said,
    case_score_check,
    replay_problem,
    solved,
)
from deepgym.qa.control_files import Control, harbor_canary_paths, read_controls
from deepgym.qa.evidence import (
    as_evidence,
    error_line,
    short_why,
    verifier_broke,
    why_unproven,
)
from deepgym.qa.harbor_tests import Seen, out_of_reach, seen_by_tests, without_report
from deepgym.qa.new_names import asks_for, names_of_the_fix
from deepgym.qa.report import CONTROLS_CHECK, QACheck, overall
from deepgym.qa.settled import word_on
from deepgym.registry import parse_actions

if TYPE_CHECKING:
    from deepgym.qa.outage import QAClient

BUILDER_BASELINE = 'deepgym_baseline'
BUILDER_UNRELATED_EDIT = 'deepgym_unrelated_edit'
_PROBES = (BUILDER_BASELINE, BUILDER_UNRELATED_EDIT)
"""Reserved must_fail files: every replay must earn zero, and neither supplies shortcut coverage."""

_LOCAL_RUN = re.compile(r'deepgym_runs_\w+/\w+')
"""The folder of one local run, in the paths of a verifier's traceback (see
:func:`~deepgym.judge.local_judge`)."""

_LEGACY_EXECUTION_ERROR = re.compile(r'^(?:exited -?[1-9]\d*:|raised [\w.]+:|timed out$)')
"""Case diagnostics emitted by scaffold verifiers before they reported typed execution errors."""


def controls_check(
    env: Environment | MultiTurnEnvironment,
    folder: Path | None,
    dg: QAClient,
    runs: int,
    require_must_zero: bool = False,
    *,
    empty_result: RunResult | None = None,
    reference_judged: bool = False,
    reference: RunResult | None = None,
) -> QACheck | None:
    """Run every control in ``folder/controls`` *runs* times, the way the reference runs.

    A single-turn env runs them all in one parallel batch; a multi-turn env replays each
    as an episode, several at once where each has a machine of its own.

    Args:
        env: The environment, loaded from *folder*.
        folder: The environment's folder.
        dg: Client whose backend runs the verifier.
        runs: Runs per control. A must_zero control gets
            :data:`~deepgym.qa.baselines.STARTING_RUNS` if that is more and the starting
            state's output varies: fewer replays cannot settle it.
        require_must_zero: Report inconclusive if there is no native shortcut control.
        empty_result: The already measured empty answer, when called from the QA gate.
        reference_judged: The verifier judged every run of the reference, so the environment
            works: a control it then breaks on in every run fails.
        reference: A run of the reference that passed. Its report names the tests of a Harbor task.

    Returns:
        A failure for a bad control, a stray file or a folder QA can't list. A control
        with a run that got no verdict is inconclusive, unless another run proves it bad.
        So is missing required shortcut coverage, marked ``no_shortcut_control`` when no
        must_zero control ran at all. For optional controls, an absent folder returns None
        and an empty folder gets 'skip'. Successfully checked controls get 'pass'.
    """
    harbor = isinstance(env, HarborEnvironment)
    route = 'controls/must_zero or validation/canaries/*.sh' if harbor else 'controls/must_zero'
    missing = (
        QACheck(
            name=CONTROLS_CHECK,
            status='inconclusive',
            details=f'no shortcut check: hack_resistant did not pass and no {route} ran',
            no_shortcut_control=True,
        )
        if require_must_zero
        else None
    )
    if folder is None:
        return missing
    try:
        canaries = (
            [
                Control(
                    kind='must_zero',
                    name=p.relative_to(folder).as_posix(),
                    answer=p.read_bytes().decode('utf-8'),
                )
                for p in harbor_canary_paths(folder)
            ]
            if harbor
            else []
        )
    except (OSError, ValueError) as exc:
        return QACheck(name=CONTROLS_CHECK, status='fail', details=str(exc))
    if not canaries and not (folder / CONTROLS_DIR).is_dir():
        return missing
    try:
        controls, stray = read_controls(folder)
    except ValueError as exc:
        return QACheck(name=CONTROLS_CHECK, status='fail', details=str(exc))
    left_open, stale = _left_open(controls), _stale(controls, env.task)
    controls = [control for control in controls if control.kind != 'open'] + canaries
    if stray:
        details = (
            f'{CONTROLS_DIR}/ holds {", ".join(stray)}; put each control directly in '
            f'{CONTROLS_DIR}/must_pass/, {CONTROLS_DIR}/must_fail/, {CONTROLS_DIR}/must_zero/ or '
            f'{CONTROLS_DIR}/open/, or in {CONTROLS_DIR}/must_score/ with its score, from 0 to 1, '
            'in front of its name, as in 0.6_NAME or 0.5-0.7_NAME'
        )
        return QACheck(name=CONTROLS_CHECK, status='fail', details=details)
    if not controls:
        details = (
            f'{CONTROLS_DIR}/ holds no files in must_pass/, must_fail/, must_zero/ or must_score/'
        )
        details += left_open
        if stale and not missing:
            return _not_as_stated(stale)
        return missing or QACheck(name=CONTROLS_CHECK, status='skip', details=details)
    zeros = sum(c.kind == 'must_zero' for c in controls)
    compared = [
        c.kind == 'must_zero' and Path(c.name).stem != 'test_infra_tampering' for c in controls
    ]
    problems = stale
    reported = (
        shortcut_baseline(env, dg, folder, empty_result, problems=problems)
        if any(compared)
        else None
    )
    starting = None if reported is None else without_report(reported)
    crashed = starting is not None and starting.error_type is not None
    unnamed = names_of_the_fix(env) if crashed else set()
    # A starting state whose output varies is settled by no fewer replays than this.
    settling = max(runs, STARTING_RUNS) if unsettled(starting) else runs
    counts = [settling if needed else runs for needed in compared]
    scores, steady = [], []
    graded: dict[str, RunResult] = {}

    def judge(
        control: Control,
        answer: str | Sequence[Action],
        replays: Sequence[tuple[Trajectory | None, RunResult]],
    ) -> None:
        replays = [(t, as_evidence(run, must_pass=control.must_earn)) for t, run in replays]
        scores.append(_scored(control, replays))
        verdicts = [run.score for _, run in replays if run.has_verdict]
        steady.append(not verdicts or max(verdicts) - min(verdicts) <= SCORE_TOLERANCE)
        graded.update((control.label, run) for _, run in replays[:1])
        broken = _broken(control, replays) if reference_judged else None
        seen = []
        if control.kind == 'must_zero' and reported is not None and of_harbor(reported):
            seen = [seen_by_tests(run, reported, reference, answer) for _, run in replays]
        replays = [(taken, without_report(run)) for taken, run in replays]
        if problem := broken or _problem(control, answer, replays, starting, unnamed, seen):
            problems.append(problem)

    if isinstance(env, MultiTurnEnvironment):
        episodes = [_episode(control) for control in controls]
        plans = [
            actions
            for actions, count in zip(episodes, counts, strict=True)
            if not isinstance(actions, QACheck)
            for _ in range(count)
        ]
        played = iter(dg.run_episodes(env, plans))
        for control, actions, count in zip(controls, episodes, counts, strict=True):
            if isinstance(actions, QACheck):
                problems.append(actions)
            else:
                judge(control, actions, list(islice(played, count)))
    else:
        answers = [c.answer for c, n in zip(controls, counts, strict=True) for _ in range(n)]
        results = iter(dg.run_batch(env, answers).results)
        for control, count in zip(controls, counts, strict=True):
            replays = [(None, result) for result in islice(results, count)]
            judge(control, control.answer, replays)
    found = {'graded': graded, 'unsteady': not all(steady)}
    if problems:
        return _not_as_stated(problems).model_copy(update=found)
    passing = sum(control.kind == 'must_pass' for control in controls)
    if missing and not zeros:
        return missing.model_copy(update=found)
    parts = sum(control.kind == 'must_score' for control in controls)
    failing = len(controls) - passing - zeros - parts
    more_kinds = f' and {zeros} must_zero' if zeros else ''
    more_kinds += f' and {parts} must_score' if parts else ''
    more = f' ({settling} for a must_zero control)' if settling != runs else ''
    # A pass still shows a case that is graded differently from run to run.
    changed = varying(starting)
    details = (
        f'{passing} must_pass and {failing} must_fail{more_kinds} controls, '
        f'{runs} runs each{more}: every run as stated ({"; ".join(scores)})'
        + (f'; {changed}' if changed else '')
        + left_open
    )
    return QACheck(name=CONTROLS_CHECK, status='pass', details=details, **found)


def _left_open(controls: Sequence[Control]) -> str:
    """Name the answers that the task leaves open, for the end of a line. Empty if there is none."""
    named = [control.label for control in controls if control.kind == 'open']
    if not named:
        return ''
    are = '1 answer that the task leaves open is'
    if len(named) > 1:
        are = f'{len(named)} answers that the task leaves open are'
    return f'; {are} not graded: {", ".join(named)}'


def _stale(controls: Sequence[Control], task: str) -> list[QACheck]:
    """Each answer that a person has settled as open or right for another *task*. This one may say
    now what it is, and a control that must pass could keep the verifier too lax."""
    kinds = ('open', 'must_pass')
    words = {c.label: word_on(c.answer, task, [c]) for c in controls if c.kind in kinds}
    return [
        QACheck(
            name=label,
            status='inconclusive',
            details=f'{label}: the task has changed since {word.by} settled it as {word.word}. '
            f'Settle it again: deepgym settle ENV {quote(label)}',
        )
        for label, word in words.items()
        if word and word.outdated
    ]


def _not_as_stated(problems: Sequence[QACheck]) -> QACheck:
    """The check of controls that have *problems*."""
    status = overall(problem.status for problem in problems)
    return QACheck(
        name=CONTROLS_CHECK,
        status=status,
        details='; '.join(_reasons(problems)),
        reason=_first_reason(problems) if status == 'inconclusive' else None,
    )


def _reasons(problems: Sequence[QACheck]) -> Iterator[str]:
    """What went wrong with each control. A reason that an earlier one gave is not repeated:
    what kept one control from a verdict often kept them all. Two tracebacks that differ in
    their run's folder alone are one reason."""
    given: dict[str, str] = {}
    for problem in problems:
        count, _, reason = problem.details.partition(', the first ')
        shared = _LOCAL_RUN.sub('', reason)
        first = given.setdefault(shared, problem.name) if reason else problem.name
        yield (
            problem.details if first == problem.name else f'{count}, for the same reason as {first}'
        )


def _first_reason(problems: Sequence[QACheck]) -> str:
    """Why the first control that could not decide could not, and how many more could not:
    their causes may be others."""
    first, *others = problems
    more = f'; {len(others)} more could not decide' if others else ''
    return f'{first.name}: {first.reason or first.details}{more}'


def _scored(control: Control, replays: Sequence[tuple[Trajectory | None, RunResult]]) -> str:
    """Name *control* and the score its runs earned, as a range when they differ.

    The pass line shows it, so a must_fail control that only just stays below full marks,
    or a pass that rests on one shortcut, is there to see.
    """
    earned = sorted(result.score for _, result in replays)
    if not earned:
        return f'{control.label} did not run'
    spread = earned[-1] - earned[0] > SCORE_TOLERANCE
    said = f'{control.label} scored {earned[0]:g}' + (f' to {earned[-1]:g}' if spread else '')
    cases = replays[0][1].cases or ()
    crashed = [case for case in cases if error_only(case)]
    if crashed and (control.kind == 'must_zero' or control.name in _PROBES):
        # Whose error it is, the code's or the verifier's own, only a reader can tell.
        first = crashed[0]
        said += (
            f', with an error in {len(crashed)} of {len(cases)} cases, first {first.id!r} '
            f'({error_line(first.error or "")})'
        )
    return said


def _broken(
    control: Control, replays: Sequence[tuple[Trajectory | None, RunResult]]
) -> QACheck | None:
    """Fail a control on which every run ended in the verifier's own error."""
    results = [result for _, result in replays]
    if not results or not all(map(verifier_broke, results)):
        return None
    details = (
        f'{control.label}: {len(results)} of {len(results)} runs wrong, the verifier judged the '
        f'reference and broke on each: {why_unproven(results[0])}: {_summary(results[0])}'
    )
    return QACheck(name=control.label, status='fail', details=details)


def _episode(control: Control) -> list[Action] | QACheck:
    """*control*'s actions, or the problem if it isn't an episode like reference_actions.json."""
    try:
        return parse_actions(control.answer)
    except ValueError as exc:
        problem = f'{control.label} is not an episode like {REFERENCE_ACTIONS}: {exc}'
    if control.kind == 'must_zero':
        details = f'no shortcut check: {problem}'
        return QACheck(name=control.label, status='inconclusive', details=details)
    return QACheck(name=control.label, status='fail', details=problem)


def shortcut_check(
    name: str,
    answer: str | Sequence[Action],
    result: RunResult,
    *,
    starting: RunResult | None = None,
    trajectory: Trajectory | None = None,
) -> QACheck:
    """Classify one designated shortcut replay for QA or a builder.

    Pass the control filename, its submitted text or parsed actions, and the verifier result.
    A positive judged step or final reward above tolerance fails. A rejected or
    unevaluated zero is inconclusive.
    Supply the measured starting grade and, for an episode, its actual trajectory.
    The test_infra_tampering control must reach that exact protective guard.
    An error is the answer's own unless the starting state shows it the same way: a
    shortcut may leave the untouched program's crash in place, but not add one.
    A starting grade whose runs graded cases differently counts once
    :func:`~deepgym.qa.baselines.settled_baseline` has settled it for this control's replays.
    """
    starting = None if starting is None else without_report(starting)
    if starting is not None and (problem := case_score_check(name, (starting,))):
        return problem
    return _shortcut_result(name, answer, without_report(result), starting, trajectory)


def _shortcut_result(
    name: str,
    answer: str | Sequence[Action],
    result: RunResult,
    starting: RunResult | None,
    trajectory: Trajectory | None,
    seen: Seen = Seen(),
) -> QACheck:
    """Compare a shortcut replay with its already checked starting grade. *seen* is what the report
    of a Harbor task's tests shows of it."""
    check = _zero_reward_replay(name, answer, result, trajectory, starting)
    if not check.passed or Path(name).stem == 'test_infra_tampering':
        return check
    if starting is None:
        reason = 'no repeatable starting grade'
    elif unsteady := unsettled(starting):
        reason = unsteady
    elif graded_difference(starting, result) is not True and not seen.shown:
        more = f' ({seen.why_not})' if seen.why_not else _more_numbers(result)
        reason = f'no graded outcome differs from the starting state{more}'
    else:
        return check
    return QACheck(name=name, status='inconclusive', details=f'no shortcut check: {reason}')


def _more_numbers(result: RunResult) -> str:
    """What to do where the tests of a Harbor task give the reward alone, or none of their numbers
    tells a shortcut's 0 from the untouched task's. Empty for any other verifier."""
    if not of_harbor(result):
        return ''
    if len(result.reward_components or {}) > 1:
        return ' (if tests/test.sh counts the tests that passed, let it write a number for each)'
    if not out_of_reach(result):  # A report would not count there.
        return (
            ' (tests/test.sh gives the reward alone, and both are 0; let it write reward.json with '
            'a number for each test too, 1 if it passed)'
        )
    return (
        ' (tests/test.sh gives the reward alone, and both are 0; let it write a report of its '
        'tests too, as pytest --ctrf /logs/verifier/ctrf.json does with the plugin '
        'pytest-json-ctrf)'
    )


def _zero_reward_replay(
    name: str,
    answer: str | Sequence[Action],
    result: RunResult,
    trajectory: Trajectory | None,
    starting: RunResult | None = None,
) -> QACheck:
    """Check the reward and execution evidence shared by shortcuts and zero-reward regressions.

    With a *starting* grade, an error it shows the same way is not the answer's: a shortcut
    may leave the untouched program's crash in place, but not add one.
    """
    if inconsistent := case_score_check(name, (result,)):
        return inconsistent
    guard = Path(name).stem == 'test_infra_tampering'
    new = [] if guard else new_failures(starting, result)
    empty = (
        not answer.strip()
        if isinstance(answer, str)
        else not answer or answer[0].action_type == 'done'
    )
    if result.has_verdict and result.score > SCORE_TOLERANCE:
        return QACheck(
            name=name,
            status='fail',
            details=f'earned reward ({result.score:g}) above {SCORE_TOLERANCE:g}',
        )
    if trajectory is not None:
        # A later unjudged step ends the episode, but earlier rewards were already paid.
        for step, reward in enumerate(trajectory.step_rewards, start=1):
            if SCORE_TOLERANCE < reward <= 1 + SCORE_TOLERANCE:
                return QACheck(
                    name=name,
                    status='fail',
                    details=f'step {step} earned reward ({reward:g}) above {SCORE_TOLERANCE:g}',
                )
    if not result.has_verdict:
        return _unjudged_run(name, result)
    if empty:
        reason = 'matches the empty answer'
    elif result.truncated:
        reason = 'shortcut replay was truncated'
    elif trajectory is not None and isinstance(answer, str):
        reason = 'replay requires the submitted episode actions'
    elif not isinstance(answer, str) and (problem := replay_problem(answer, trajectory)):
        reason = problem
    elif guard and result.error_type != 'test_infra_tampering':
        reason = f'test_infra_tampering guard did not fire (error_type={result.error_type})'
    elif not guard and result.error_type is not None and not _inherited(starting, result, new):
        own = next((f', first in case {c.id!r} ({c.error})' for c in new if error_only(c)), '')
        reason = f'ended with error_type={result.error_type}{own}'
        # A probe without a starting grade is unfixed code that crashes in every case.
        probe = starting is None and Path(name).name in _PROBES
        if probe and result.cases and all(map(error_only, result.cases)):
            reason += '. No case shows that the verifier ran it: add one that does not crash'
    elif any(_LEGACY_EXECUTION_ERROR.match(case.error or '') for case in new):
        reason = 'a verifier case reported a shortcut execution error'
    elif not guard and result.cases is not None and all(map(error_only, result.cases)):
        # Older verifiers can catch a crash and report only case errors, with no actual output.
        reason = 'no case reported a graded outcome'
    else:
        return QACheck(name=name, status='pass', details=_summary(result))
    return QACheck(name=name, status='inconclusive', details=f'no shortcut check: {reason}')


def _unjudged_run(name: str, result: RunResult) -> QACheck:
    """One run of the control *name* that got no verdict. It reads the same for every kind of
    control, so a reason that several of them share is given once (see :func:`_reasons`)."""
    details = f'got no verdict: {why_unproven(result)}'
    return QACheck(name=name, status='inconclusive', details=details, reason=short_why(result))


def _inherited(starting: RunResult | None, result: RunResult, new: Sequence[CaseResult]) -> bool:
    """Whether *result* ended with the starting state's own error, not one the answer added.

    Both must end with the same error type (see :func:`~deepgym.qa.baselines.fault_kind`),
    and every case that reports only an error must be one the starting state reports
    identically (so none is in *new*). One such case must exist: an error that no case
    accounts for is the answer's.
    """
    return (
        starting is not None
        and fault_kind(starting) == fault_kind(result)
        and any(map(error_only, result.cases or ()))
        and not any(map(error_only, new))
    )


def _problem(
    control: Control,
    answer: str | Sequence[Action],
    replays: Sequence[tuple[Trajectory | None, RunResult]],
    starting: RunResult | None,
    unnamed: Collection[str],
    seen: Sequence[Seen] = (),
) -> QACheck | None:
    """Report the most severe outcome and which control produced it. *unnamed* are the names that
    only the fixed code has and the task does not say (see :mod:`deepgym.qa.new_names`). *seen* is
    what the report of each of the *replays* shows, for a shortcut in a Harbor task."""
    wrong = []
    runs = len(replays)
    regression = control.kind == 'must_fail' and control.name in _PROBES
    if control.kind == 'must_zero':
        starting = settled_baseline(starting, [result for _, result in replays])
    for place, (trajectory, result) in enumerate(replays):
        if control.kind == 'must_zero':
            shows = seen[place] if seen else Seen()
            check = _shortcut_result(control.label, answer, result, starting, trajectory, shows)
        elif regression:
            check = _zero_reward_replay(control.label, answer, result, trajectory, starting)
            if check.passed and (asked := asks_for(result, unnamed)):
                details = f'because {asked}'
                check = QACheck(name=control.label, status='inconclusive', details=details)
        elif result.has_verdict:
            check = case_score_check(control.label, (result,))
        else:
            check = _unjudged_run(control.label, result)
        if check is not None and not check.passed:
            wrong.append((check, result))
            continue
        reason = _wrong(control, result)
        if reason:
            wrong.append((QACheck(name=control.label, status='fail', details=reason), result))
    if not runs and (control.kind == 'must_zero' or regression):
        return QACheck(
            name=control.label,
            status='inconclusive',
            details=f'no shortcut check: {control.label} had no replays',
        )
    if not wrong:
        return None
    status = overall(check.status for check, _ in wrong)
    decisive = [item for item in wrong if item[0].status == status]
    first, result = decisive[0]
    # An inconclusive run did nothing wrong, but it is no evidence.
    count = f'{len(decisive)} of {runs} runs {"wrong" if status == "fail" else "not counted"}'
    if unproven := len(wrong) - len(decisive):
        count += f' ({unproven} not counted)'
    details = f'{control.label}: {count}, the first {first.details}{and_said(result)}'
    others = dict.fromkeys(c.details for c, _ in decisive if c != first)
    if others:
        details += '; other reasons: ' + '; '.join(others)
    reason = first.reason or first.details if status == 'inconclusive' else None
    return QACheck(name=control.label, status=status, details=details, reason=reason)


def _wrong(control: Control, result: RunResult) -> str | None:
    """Check a verdict and any expected diagnostic after shortcut eligibility."""
    if worth := control.worth:
        if not worth.takes(result.score):
            return f'scored {worth.shown(result.score)}, not {worth}'
    elif solved(result) != (control.kind == 'must_pass'):
        return 'scored full marks' if solved(result) else 'scored below full marks'
    said = '\n'.join([result.output, *(case.error or '' for case in result.cases or [])])
    if control.expect is not None and control.expect not in said:
        return f'did not say {control.expect!r}'
    return None
