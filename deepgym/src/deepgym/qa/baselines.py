"""Native answers for grading the untouched starting state."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from deepgym.models import (
    REFERENCE_FILES,
    SCORE_TOLERANCE,
    CaseResult,
    Environment,
    MultiTurnEnvironment,
    RunResult,
    of_harbor,
)
from deepgym.qa.checks import case_score_check, episode
from deepgym.qa.harbor_tests import same_report, without_report
from deepgym.qa.report import QACheck
from deepgym.solution_runtime import _diff_path

if TYPE_CHECKING:
    from deepgym.core import DeepGym

_FILE_HUNK = re.compile(
    r'^(--- [^\n]+)\n(\+\+\+ [^\n]+)\n@@ -',
    re.MULTILINE,
)


def unchanged_patch(reference_diff: str) -> str:
    """Use a native zero-width hunk: no bytes are inserted, removed or rewritten."""
    for old, new in _FILE_HUNK.findall(reference_diff.replace('\r\n', '\n')):
        target = _diff_path(old)
        if target == _diff_path(new) and target != '/dev/null':
            return f'{old}\n{new}\n@@ -0,0 +0,0 @@\n'
    raise ValueError('reference patch has no hunk for an existing file')


def _missing_solution(run: RunResult) -> bool:
    """The empty stateless answer was rejected before producing case observations."""
    return (
        run.error_type == 'solution_error'
        and not run.cases
        and not run.reward_components
        and 'tests_exit_code' not in (run.metrics or {})
        and not run.passed
        and run.score <= SCORE_TOLERANCE
    )


def fault_kind(run: RunResult) -> str | None:
    """*run*'s error type, with a hang named like a crash. A program can do both, and its run
    is then named after the first: only the cases tell which fault is still there."""
    return 'solution_error' if run.error_type == 'solution_timeout' else run.error_type


STARTING_RUNS = 8
"""How often the starting state is graded, and how many replays it takes to settle one
whose output varies.

Only repetition tells a shortcut from an unchanged program whose output varies: one of
the two must show a single outcome on every run, and the other never show it. Two runs
of each let an unchanged program through more than one time in five. With eight runs of
the one that repeats, the program most likely to get through does so about once in 150
against two replays (it gives one output four times in five) and once in 2,000 against
four (two times in three). Where the starting runs differ, each case that varies on its
own gives it one more chance, of at most 1 in 33,000 (two outcomes, each half the time).
"""


class StartingGrade(RunResult):
    """The starting state's first run, when a later run graded some cases differently."""

    varied: tuple[CaseResult, ...] = ()
    """Those cases as later runs reported them, each different outcome once. While any are
    listed the grade compares with nothing; :func:`settled_baseline` settles them for one
    control's replays."""


def _key(case: CaseResult) -> tuple[str, str, str]:
    """What tells a case apart across runs: its id, input and expected output."""
    return case.id, case.input_summary, case.expected_summary


def _row(case: CaseResult) -> tuple:
    """A case's key, then what was graded: passed, actual output, score."""
    return _key(case), case.passed, case.actual_summary, case.score


def _rows(cases: Iterable[CaseResult]) -> list[tuple]:
    """Each case's row, sorted."""
    return sorted(map(_row, cases))


def _row_differs(a: tuple, b: tuple) -> bool:
    """Whether two rows of one case differ in passed, actual output or score."""
    return a[1:3] != b[1:3] or abs(a[3] - b[3]) > SCORE_TOLERANCE


def _observed(run: RunResult) -> bool:
    """Whether *run* graded at least one case on what the program did."""
    return any(c.passed or c.actual_summary for c in run.cases or ())


def error_only(case: CaseResult) -> bool:
    """Whether *case* reports an error and nothing the program did: no graded outcome."""
    return not (case.passed or case.actual_summary or not case.error)


def without_own_crash(run: RunResult) -> RunResult:
    """*run* without its ``error_type``, if that is a crash or a hang that its cases account for:
    one reports only an error, and another shows what the answer did. A verifier that breaks and
    ends the run leaves no cases, so its error stays. One that reports its own error as a case's
    looks like the answer's crash, so whoever counts such a run has to show that error."""
    if fault_kind(run) != 'solution_error' or not _observed(run):
        return run
    crashed = any(map(error_only, run.cases or ()))
    return run.model_copy(update={'error_type': None}) if crashed else run


def _totals_differ(before: RunResult, after: RunResult) -> bool:
    """Whether the score, a reward component or the tests' exit status differs.

    For two runs :func:`graded_difference` found comparable: the same component names.
    """
    old, new = before.reward_components or {}, after.reward_components or {}
    first, second = ((run.metrics or {}).get('tests_exit_code') for run in (before, after))
    return (
        abs(before.score - after.score) > SCORE_TOLERANCE
        or any(abs(new[name] - value) > SCORE_TOLERANCE for name, value in old.items())
        or first != second
    )


def graded_difference(starting: RunResult, result: RunResult) -> bool | None:
    """Compare observable grades, or return None if the runs used different criteria.

    A starting state that ended with an error after grading cases (the untouched program
    crashes on some inputs) compares with a result that keeps that error or has none.
    A :class:`StartingGrade` with cases still listed as varied compares with nothing.
    """
    if (
        not starting.has_verdict
        or not result.has_verdict
        or starting.truncated
        or result.truncated
        or starting.seed != result.seed
        or (isinstance(starting, StartingGrade) and starting.varied)
    ):
        return None
    if starting.error_type is not None or result.error_type is not None:
        if _missing_solution(starting):
            if _missing_solution(result):
                return False
            if result.error_type is None and _observed(result):
                return True
            return None
        if fault_kind(result) not in (None, fault_kind(starting)) or not _observed(starting):
            return None

    before, after = starting.reward_components or {}, result.reward_components or {}
    if before.keys() != after.keys() or (starting.cases is None) != (result.cases is None):
        return None
    tests = [run.metrics or {} for run in (starting, result)]
    if any('tests_exit_code' in metrics for metrics in tests) and not all(
        type(metrics.get('tests_exit_code')) is int for metrics in tests
    ):
        return None

    left, right = _rows(starting.cases or ()), _rows(result.cases or ())
    if [row[0] for row in left] != [row[0] for row in right]:
        return None
    return _totals_differ(starting, result) or any(
        _row_differs(a, b) for a, b in zip(left, right, strict=True)
    )


def _starting_grade(runs: Sequence[RunResult]) -> RunResult | None:
    """Return the first of *runs* as the starting grade, or None if another does not bear it out.

    The error type (see :func:`fault_kind`), score, reward components, tests' exit status
    and list of cases must repeat in every run. What a case shows may change: a bug can be
    output that differs from run to run. Each such outcome is kept in
    :attr:`StartingGrade.varied`.
    """
    first, *repeats = runs
    varied: dict[tuple, CaseResult] = {}
    for repeat in repeats:
        differs = graded_difference(first, repeat)
        if differs is None:
            return None
        if not differs:
            continue
        if fault_kind(first) != fault_kind(repeat) or _totals_differ(first, repeat):
            return None
        pairs = zip(_rows(first.cases or ()), _rows(repeat.cases or ()), strict=True)
        changed = {b for a, b in pairs if _row_differs(a, b)}
        varied.update((row, case) for case in repeat.cases or () if (row := _row(case)) in changed)
    if not varied:
        return first
    return StartingGrade(**first.model_dump(exclude={'has_verdict'}), varied=tuple(varied.values()))


def settled_baseline(starting: RunResult | None, replays: Sequence[RunResult]) -> RunResult | None:
    """Return the starting grade to compare one control's *replays* with.

    A starting state that graded a case differently from run to run shows that output
    varies here, so one replay that differs from it proves nothing: an unchanged answer
    differs too. The control counts when it is repeatable where it differs:
    :data:`STARTING_RUNS` or more replays that grade one case the same way, with an
    outcome no starting run showed for that case. That case may be one the starting
    state graded the same way every time: a case that varies does not hide what the
    control does to another. The grade is then returned with no case listed as varied,
    so it compares as an ordinary one. Otherwise it is returned as it is.
    """
    if (
        not isinstance(starting, StartingGrade)
        or not starting.varied
        or len(replays) < STARTING_RUNS
    ):
        return starting
    seen: dict[tuple, list[tuple]] = {}
    for row in map(_row, (*(starting.cases or ()), *starting.varied)):
        seen.setdefault(row[0], []).append(row)
    keys = sorted(map(_key, starting.cases or ()))
    shown, *others = (_rows(run.cases or ()) for run in replays)
    if any([row[0] for row in run] != keys for run in (shown, *others)):
        return starting
    novel = any(
        all(_row_differs(row, old) for old in seen[row[0]])
        and not any(_row_differs(row, other[at]) for other in others)
        for at, row in enumerate(shown)
    )
    return starting.model_copy(update={'varied': ()}) if novel else starting


def varying(starting: RunResult | None) -> str | None:
    """Say how many cases the runs of *starting* graded differently, and show one of them."""
    if not isinstance(starting, StartingGrade) or not starting.varied:
        return None
    later = starting.varied[0]
    first = next(case for case in starting.cases or () if _key(case) == _key(later))
    was, then = (
        f'{"passed" if case.passed else "failed"} with {case.actual_summary!r}'
        for case in (first, later)
    )
    changed = len({_key(case) for case in starting.varied})
    return (
        f'{changed} of {len(starting.cases or ())} cases changed between the {STARTING_RUNS} '
        f'runs of the starting state (case {later.id!r} {was}, then {then})'
    )


def unsettled(starting: RunResult | None) -> str | None:
    """Say why *starting* compares with nothing, naming a case its runs graded differently."""
    if (changed := varying(starting)) is None:
        return None
    return (
        f'{changed}, so one replay that differs proves nothing; this answer counts only if '
        f'{STARTING_RUNS} or more replays grade some case the same way, with an outcome no '
        'starting run showed for it'
    )


_PER_RUN = re.compile(
    r"""(?<=solution call exceeded )[\d.]+(?=s\b)|(?<=' timed out after )[\d.e-]+(?= seconds)"""
    r"""|(?<=/)(?:tmp|deepgym_(?:[a-z]+_)*)[a-z0-9_]{8}(?=/)|(?<=", line )\d+"""
    r"""|(?<= at )0x[0-9a-f]+"""
)
"""What two runs can word differently about one crash of an answer: the seconds a hang was given,
which its run had left, the name of a temporary folder, the number of a line in a traceback, which
an edit above it moves, and the address of an object that the error shows."""


def new_failures(starting: RunResult | None, result: RunResult) -> list[CaseResult]:
    """Return the failed cases of *result* that *starting* does not report identically.

    A failure the starting state reports with the same outcome and error text (but for
    :data:`_PER_RUN`) is its own (the untouched program crashes on that input); any other is
    the answer's.
    """

    def whole(case: CaseResult) -> tuple:
        error = case.error and _PER_RUN.sub('', case.error)
        return _key(case), case.passed, case.actual_summary, case.score, error

    before = {whole(case) for case in starting.cases or ()} if starting is not None else set()
    return [case for case in result.cases or () if not case.passed and whole(case) not in before]


def shortcut_baseline(
    env: Environment | MultiTurnEnvironment,
    dg: DeepGym,
    folder: Path | None,
    empty_result: RunResult | None = None,
    *,
    problems: list[QACheck] | None = None,
) -> RunResult | None:
    """Return the starting grade when :data:`STARTING_RUNS` pristine runs bear each other out.

    It is a :class:`StartingGrade` when the runs graded some cases differently. That of a Harbor
    task has the report of its tests as its cases, if each run left the same one.
    """
    graded = [] if empty_result is None else [empty_result]
    if isinstance(env, MultiTurnEnvironment):
        graded += [episode(env, [], dg) for _ in range(STARTING_RUNS - len(graded))]
        stateless = False
    else:
        answer = ''
        if folder is None and env.verifier_path is not None:
            folder = env.verifier_path.parent
        if folder is not None:
            reference = next((folder / f for f in REFERENCE_FILES if (folder / f).is_file()), None)
            if reference is not None and reference.suffix == '.diff':
                try:
                    answer = unchanged_patch(reference.read_text(encoding='utf-8'))
                except (OSError, ValueError):
                    return None
                graded = []
        stateless = (
            not answer
            and env.type == 'coding'
            and not hasattr(env, 'run_with_deepgym')
            and not {'patch', 'diff'}.intersection(env.tags)
        )
        # As in single_turn_results, a provider error produces a no-verdict result.
        graded += dg.run_batch(env, [answer] * (STARTING_RUNS - len(graded))).results
    judged = [without_report(run) for run in graded]
    if inconsistent := case_score_check('starting_state', judged):
        if problems is not None:
            problems.append(inconsistent)
        return None
    first = judged[0]
    missing = stateless and _missing_solution(first)
    if first.error_type is not None and not (missing or _observed(first)):
        return None
    starting = _starting_grade(judged)
    if starting is None or not of_harbor(starting):
        return starting
    return starting.model_copy(update={'cases': same_report(graded)})
