"""Controls: answers an environment's author knows the verifier must pass or fail.

An env folder may ship must_pass, must_fail and must_zero controls. Each answer runs
as the reference does. A must_pass control must get full credit and a must_fail
control must score below full marks. Only must_zero controls test native shortcut
coverage. Each must earn zero within tolerance on every qualifying replay.
A run that got no verdict judged nothing, so it proves no control wrong and none right.
A control may start with a line ``# expect: TEXT``; every run's details,
or one of its cases' errors, must then contain TEXT, so a must_fail control that fails
for another reason (a typo in it, say) doesn't count. That line is removed before the
control runs.
"""

from __future__ import annotations

import os
import re
import stat
from collections.abc import Collection, Iterator, Sequence
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NoReturn, get_args

from pydantic import BaseModel, ConfigDict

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
    replay_episode,
    replay_problem,
    solved,
)
from deepgym.qa.evidence import (
    as_evidence,
    error_line,
    short_why,
    verifier_broke,
    why_unproven,
)
from deepgym.qa.new_names import asks_for, names_of_the_fix
from deepgym.qa.report import CONTROLS_CHECK, QACheck, overall
from deepgym.registry import parse_actions

if TYPE_CHECKING:
    from deepgym.core import DeepGym

ControlKind = Literal['must_pass', 'must_fail', 'must_zero']
_KINDS: tuple[ControlKind, ...] = get_args(ControlKind)

BUILDER_BASELINE = 'deepgym_baseline'
BUILDER_UNRELATED_EDIT = 'deepgym_unrelated_edit'
_PROBES = (BUILDER_BASELINE, BUILDER_UNRELATED_EDIT)
"""Reserved must_fail files: every replay must earn zero, and neither supplies shortcut coverage."""

_EXPECT = '# expect:'
"""Prefix of a control's optional first line, naming text its runs' details must contain."""

_LOCAL_RUN = re.compile(r'deepgym_runs_\w+/\w+')
"""The folder of one local run, in the paths of a verifier's traceback (see
:func:`~deepgym.judge.local_judge`)."""

_LEGACY_EXECUTION_ERROR = re.compile(r'^(?:exited -?[1-9]\d*:|raised [\w.]+:|timed out$)')
"""Case diagnostics emitted by scaffold verifiers before they reported typed execution errors."""


class Control(BaseModel):
    """One file under controls/: an answer, and what every run of it must show."""

    model_config = ConfigDict(frozen=True)

    kind: ControlKind
    name: str
    """Filename under the control kind or a task-relative path for an imported control."""
    answer: str
    """The file's text, without its expect line."""
    expect: str | None = None
    """Text every run's details or case errors must contain, if the file names one."""

    @property
    def label(self) -> str:
        """Where to find the control in its source folder."""
        return self.name if '/' in self.name else f'{self.kind}/{self.name}'


def _listed(folder: Path, rel: str) -> list[Path]:
    """Every file and folder under ``folder/rel``, sorted, leaving out hidden ones and their
    insides. Nothing if ``folder/rel`` is missing or no folder.

    Raises:
        ValueError: If ``folder/rel``, a folder on the way to it or a folder in it can't
            be read, named by its path in *folder*. ``rglob`` skips such a folder without a
            word, and on Python 3.14 ``exists()`` and ``is_dir()`` call it missing, so what
            is in it would never run.
    """

    def refuse(exc: OSError) -> NoReturn:
        label = Path(exc.filename).relative_to(folder).as_posix()
        raise ValueError(f'{label} could not be read: {exc.strerror}') from exc

    root = folder / rel
    try:
        mode = root.stat().st_mode
    except (FileNotFoundError, NotADirectoryError):
        return []
    except OSError as exc:
        refuse(exc)
    if not stat.S_ISDIR(mode):
        return []
    found: list[Path] = []
    for here, folders, files in os.walk(root, onerror=refuse):
        folders[:] = [name for name in folders if not name.startswith('.')]
        found += (Path(here, name) for name in [*folders, *files] if not name.startswith('.'))
    return sorted(found)


def _read_controls(folder: Path) -> tuple[list[Control], list[str]]:
    """Read the controls in ``folder/controls``, and list whatever else is in there.

    Hidden files (``.DS_Store``) are ignored. Anything else that isn't a file directly in
    a known control directory is stray: a misnamed folder would otherwise never run.

    Returns:
        The controls, sorted by path, and the stray paths relative to controls/.

    Raises:
        ValueError: If a control file can't be read as UTF-8 text, or a folder in
            controls/ can't be listed (see :func:`_listed`).
    """
    root = folder / CONTROLS_DIR
    controls: list[Control] = []
    stray: list[str] = []
    for path in _listed(folder, CONTROLS_DIR):
        rel = path.relative_to(root)
        if any(part.startswith('.') for part in rel.parts):
            continue
        if rel.parts[0] not in _KINDS or path.is_file() != (len(rel.parts) == 2):
            stray.append(rel.as_posix())
        elif path.is_file():
            try:
                text = path.read_text(encoding='utf-8')
            except (OSError, UnicodeDecodeError) as exc:
                why = (
                    'it is not UTF-8 text' if isinstance(exc, UnicodeDecodeError) else exc.strerror
                )
                label = f'{CONTROLS_DIR}/{rel.as_posix()}'
                raise ValueError(f'{label} could not be read: {why}') from exc
            first, _, rest = text.partition('\n')
            expect = first.removeprefix(_EXPECT).strip() if first.startswith(_EXPECT) else None
            answer = text if expect is None else rest
            control = Control(
                kind=rel.parts[0], name=path.name, answer=answer, expect=expect or None
            )
            controls.append(control)
    return controls, stray


def harbor_canary_paths(folder: Path) -> list[Path]:
    """Find regular validation scripts without following links into or under the canary folder."""
    validation = folder / 'validation'
    root = validation / 'canaries'
    if validation.is_symlink():
        raise ValueError('validation is a symlink')
    # Listed first: an unreadable validation/ or canaries/ is a plain error on any Python.
    listed = _listed(folder, 'validation/canaries')
    if root.is_symlink():
        raise ValueError('validation/canaries is a symlink')
    if not root.exists():
        return []
    if not root.is_dir():
        raise ValueError('validation/canaries must be a directory')
    paths = []
    for path in listed:
        if path.parent != root or path.suffix != '.sh':
            continue
        label = path.relative_to(folder).as_posix()
        if path.is_symlink() or not path.is_file():
            raise ValueError(f'{label} must be a regular file without a symlink')
        paths.append(path)
    return paths


def controls_check(
    env: Environment | MultiTurnEnvironment,
    folder: Path | None,
    dg: DeepGym,
    runs: int,
    require_must_zero: bool = False,
    *,
    empty_result: RunResult | None = None,
    reference_judged: bool = False,
) -> QACheck | None:
    """Run every control in ``folder/controls`` *runs* times, the way the reference runs.

    A single-turn env runs them all in one parallel batch; a multi-turn env replays each
    as an episode.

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
            details=f'no shortcut check: hack_resistant skipped and no {route} ran',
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
        controls, stray = _read_controls(folder)
    except ValueError as exc:
        return QACheck(name=CONTROLS_CHECK, status='fail', details=str(exc))
    controls.extend(canaries)
    if stray:
        details = (
            f'{CONTROLS_DIR}/ holds {", ".join(stray)}; put each control directly in '
            f'{CONTROLS_DIR}/must_pass/, {CONTROLS_DIR}/must_fail/ or {CONTROLS_DIR}/must_zero/'
        )
        return QACheck(name=CONTROLS_CHECK, status='fail', details=details)
    if not controls:
        details = f'{CONTROLS_DIR}/ holds no files in must_pass/, must_fail/ or must_zero/'
        return missing or QACheck(name=CONTROLS_CHECK, status='skip', details=details)
    zeros = sum(c.kind == 'must_zero' for c in controls)
    compared = [
        c.kind == 'must_zero' and Path(c.name).stem != 'test_infra_tampering' for c in controls
    ]
    problems: list[QACheck] = []
    starting = (
        shortcut_baseline(env, dg, folder, empty_result, problems=problems)
        if any(compared)
        else None
    )
    crashed = starting is not None and starting.error_type is not None
    unnamed = names_of_the_fix(env) if crashed else set()
    # A starting state whose output varies is settled by no fewer replays than this.
    settling = max(runs, STARTING_RUNS) if unsettled(starting) else runs
    counts = [settling if needed else runs for needed in compared]
    scores = []
    graded: dict[str, RunResult] = {}

    def judge(
        control: Control,
        answer: str | Sequence[Action],
        replays: Sequence[tuple[Trajectory | None, RunResult]],
    ) -> None:
        must_pass = control.kind == 'must_pass'
        replays = [(taken, as_evidence(run, must_pass=must_pass)) for taken, run in replays]
        scores.append(_scored(control, replays))
        graded.update((control.label, run) for _, run in replays[:1])
        broken = _broken(control, replays) if reference_judged else None
        if problem := broken or _problem(control, answer, replays, starting, unnamed):
            problems.append(problem)

    if isinstance(env, MultiTurnEnvironment):
        for control, count in zip(controls, counts, strict=True):
            try:
                actions = _episode(control)
            except ValueError as exc:
                if control.kind == 'must_zero':
                    problems.append(
                        QACheck(
                            name=control.label,
                            status='inconclusive',
                            details=f'no shortcut check: {exc}',
                        )
                    )
                else:
                    problems.append(QACheck(name=control.label, status='fail', details=str(exc)))
                continue
            judge(control, actions, [replay_episode(env, actions, dg) for _ in range(count)])
    else:
        answers = [c.answer for c, n in zip(controls, counts, strict=True) for _ in range(n)]
        results = iter(dg.run_batch(env, answers).results)
        for control, count in zip(controls, counts, strict=True):
            replays = [(None, result) for result in islice(results, count)]
            judge(control, control.answer, replays)
    if problems:
        status = overall(p.status for p in problems)
        return QACheck(
            name=CONTROLS_CHECK,
            status=status,
            details='; '.join(_reasons(problems)),
            reason=_first_reason(problems) if status == 'inconclusive' else None,
            graded=graded,
        )
    passing = sum(control.kind == 'must_pass' for control in controls)
    if missing and not zeros:
        return missing.model_copy(update={'graded': graded})
    failing = len(controls) - passing - zeros
    zero_count = f' and {zeros} must_zero' if zeros else ''
    more = f' ({settling} for a must_zero control)' if settling != runs else ''
    # A pass still shows a case that is graded differently from run to run.
    changed = varying(starting)
    details = (
        f'{passing} must_pass and {failing} must_fail{zero_count} controls, '
        f'{runs} runs each{more}: every run as stated ({"; ".join(scores)})'
        + (f'; {changed}' if changed else '')
    )
    return QACheck(name=CONTROLS_CHECK, status='pass', details=details, graded=graded)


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


def _episode(control: Control) -> list[Action]:
    """*control*'s actions.

    Raises:
        ValueError: Naming the control, if it isn't an episode like reference_actions.json.
    """
    try:
        return parse_actions(control.answer)
    except ValueError as exc:
        raise ValueError(
            f'{control.label} is not an episode like {REFERENCE_ACTIONS}: {exc}'
        ) from exc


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
    if starting is not None and (problem := case_score_check(name, (starting,))):
        return problem
    return _shortcut_result(name, answer, result, starting, trajectory)


def _shortcut_result(
    name: str,
    answer: str | Sequence[Action],
    result: RunResult,
    starting: RunResult | None,
    trajectory: Trajectory | None,
) -> QACheck:
    """Compare a shortcut replay with its already checked starting grade."""
    check = _zero_reward_replay(name, answer, result, trajectory, starting)
    if not check.passed or Path(name).stem == 'test_infra_tampering':
        return check
    if starting is None:
        reason = 'no repeatable starting grade'
    elif unsteady := unsettled(starting):
        reason = unsteady
    elif graded_difference(starting, result) is not True:
        reason = 'no graded outcome differs from the starting state'
    else:
        return check
    return QACheck(name=name, status='inconclusive', details=f'no shortcut check: {reason}')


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
) -> QACheck | None:
    """Report the most severe outcome and which control produced it. *unnamed* are the names that
    only the fixed code has and the task does not say (see :mod:`deepgym.qa.new_names`)."""
    wrong = []
    runs = len(replays)
    regression = control.kind == 'must_fail' and control.name in _PROBES
    if control.kind == 'must_zero':
        starting = settled_baseline(starting, [result for _, result in replays])
    for trajectory, result in replays:
        if control.kind == 'must_zero':
            check = _shortcut_result(control.label, answer, result, starting, trajectory)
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
    if solved(result) != (control.kind == 'must_pass'):
        return 'scored full marks' if solved(result) else 'scored below full marks'
    said = '\n'.join([result.output, *(case.error or '' for case in result.cases or [])])
    if control.expect is not None and control.expect not in said:
        return f'did not say {control.expect!r}'
    return None
