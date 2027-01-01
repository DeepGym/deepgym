"""The lines ``deepgym screen`` prints: one per finished task, then what the screen cost and how
hard the tasks are. On a terminal it also says what it waits for."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Collection, Sequence
from datetime import timedelta
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from deepgym.screen_attempt import ScreenAttempt

_DIFFICULTY = {
    'solved': 'easy',
    'learnable': 'medium',
    'flat_partial': 'hard',
    'out_of_reach': 'hard',
}
"""Which word for its difficulty fits a task in each band that was measured."""

CUT_OFF = "Cut off by a limit, such as the model's output limit, and counted as not solved"
"""What some attempts without a pass are. No score and no rate tells them from wrong answers."""


def _usd(cost: float | None) -> str:
    """Write a cost to the millionth of a dollar; an unknown cost never reads as 0."""
    if cost is None:
        return 'unknown'
    dollars, fraction = f'{cost:.6f}'.split('.')
    return f'${dollars}.{fraction.rstrip("0").ljust(2, "0")}'


def start_line(tasks: Collection[str], models: Collection[str], attempts: int, gate: bool) -> str:
    """Say what the screen runs, as the first line of a task can take long."""
    count = f'{"up to " if gate else ""}{attempts} attempt{"s" if attempts > 1 else ""}'
    each = ' each' if len(models) > 1 else ''
    on = next(iter(tasks)) if len(tasks) == 1 else f'each of {len(tasks)} tasks'
    return f'Running {count}{each} with {" and ".join(models)} on {on}. That can take many minutes.'


def attempt_line(
    attempt: ScreenAttempt, model: str, number: int, attempts: int, seconds: float
) -> str:
    """Sum up an attempt that has ended."""
    came = 'no verdict' if attempt.score is None else f'score {round(attempt.score, 3)}'
    why = f' ({attempt.reason})' if attempt.reason else ''
    took = timedelta(seconds=int(seconds))
    return f'Attempt {number} of {attempts} with {model}: {came}{why} after {took}'


def task_line(row: dict, *, priced: bool) -> str:
    """Sum up a finished task: its band, counts, start state, policy stops, costs and attempts
    not run, or why its start state stopped it."""
    if (start := row['start_state']) and start['stopped']:
        return f'{row["task_id"]}\tstopped: {start["stopped"]}'
    fields = [
        row['task_id'],
        row['band'],
        f'{row["valid"]} valid',
        f'{row["no_verdict"]} without verdict',
        f'pass_rate={row["pass_rate"]}',
        f'reward_variance={row["reward_variance"]}',
    ]
    if start:
        fault = f' ({start["error_type"]})' if start['error_type'] else ''
        fields.append(f'start_state={start["score"]}{fault}')
    if failures := row['policy_failures']:
        stops = ','.join(f'{reason}:{count}' for reason, count in sorted(failures.items()))
        fields.append(f'policy_failures={stops}')
    if row['truncated']:
        fields.append(f'truncated={row["truncated"]}')
    costs = [attempt['cost_usd'] for attempt in row['attempts']]
    if costs and (priced or any(cost is not None for cost in costs)):
        fields.append('costs=' + ','.join(_usd(cost) for cost in costs))
    if row['not_run']:
        fields.append(f'{len(row["not_run"])} {row["not_run"][0]["reason"]}')
    return '\t'.join(fields)


def cost_lines(summary: dict, *, priced: bool, max_spend: float | None) -> list[str]:
    """Say what the screen cost and, when its spend limit kept attempts from starting, why."""
    ran, unknown = summary['attempts'], summary['unknown_cost_attempts']
    known = _usd(summary['known_cost_usd'])
    why = '; '.join(summary['unknown_cost_reasons'])  # a host login's reason, say
    unpriced = f'; attempts with no per-token price: {why}' if why else ''
    if not unknown:
        total = f'{known} (attempts: {ran})'
    elif unknown < ran:
        others = f'without a known cost: {unknown}, the others: {known}'
        total = f'unknown (attempts: {ran}, {others}{unpriced})'
    elif why:
        total = f'unknown (attempts: {ran}{unpriced})'
    elif priced:
        total = f'unknown (attempts: {ran}, without a known cost: {unknown})'
    else:
        total = f'unknown (attempts: {ran}, no --prices file)'
    lines = [f'Total cost: {total}']
    if summary['not_run'] and max_spend is not None:  # else the login's limit kept them
        limit = f'the limit of {_usd(max_spend)}'
        reached = _usd(summary['limit_reached_at_usd'])
        if unknown:
            why = f'an attempt has no known cost, so {limit} could not be checked'
        elif reached == known:
            why = f'{limit} was reached at {known}'
        else:
            running = f'with the attempts that were running, the total is {known}'
            why = f'{limit} was reached at {reached}; {running}'
        lines.append(f'Not run (spend limit): {summary["not_run"]} ({why})')
    return lines


def _unanswered(row: dict) -> bool:
    """Whether the model finished no answer to the task of *row*: it reached its output limit in
    each attempt that counts, say, or refused. Such zeros don't make the task hard."""
    return row['band'] == 'out_of_reach' and sum(row['policy_failures'].values()) == row['valid']


def difficulty_line(
    rows: Sequence[dict],
    model: str,
    *,
    harbor: bool = False,
    effort: str | None = None,
    agent: str | None = None,
) -> str | None:
    """Say which word for its difficulty each of the finished tasks *rows* earned with *model*, None
    if none ran often enough. A person puts it into a gym's metadata: no program writes it there.
    With *harbor* some of them are tasks of Harbor's, which have none. *effort* is the level that
    was asked for, if one was, and *agent* the one that asked."""
    unanswered = [row for row in rows if _unanswered(row)]
    bands = Counter(row['band'] for row in rows if not _unanswered(row))
    found = {band: word for band, word in _DIFFICULTY.items() if bands[band]}
    several = len(found) + bool(unanswered) > 1
    words = [
        f'{word} where it says {band} ({bands[band]})' if several else word
        for band, word in found.items()
    ]
    if unanswered:  # Their rows say out_of_reach as well, so they are named.
        which = f': {", ".join(row["task_id"] for row in unanswered)}' if several else ''
        words.append(f'not measured because the model finished no answer{which}')
    if not words:
        return None
    by = f'{model} at effort {effort}' if effort else model
    said = f'Difficulty, going by {by}: {", ".join(words)}.'
    cut_off = any('output_limit' in row['policy_failures'] for row in unanswered)
    if cut_off and not effort and _high_is_less(unanswered, agent):
        said += ' Try --effort high.'
    how = 'To let a gym say so, put the word into its metadata.json before you approve it.'
    return f'{said} {how}' if found and not harbor else said


def _high_is_less(rows: Sequence[dict], agent: str | None) -> bool:
    """Whether the effort high is less than *rows* were asked for. Codex takes no level."""
    asked = {asked_effort(attempt, agent) for row in rows for attempt in row['attempts']}
    return agent != 'codex' and not asked <= {'high', 'medium', 'low', 'minimal', None}


def asked_effort(attempt: dict, agent: str | None) -> str | None:
    """The effort that *agent* asked for in an *attempt* of a report, None if it names none. Claude
    Code with a login in a sandbox gets max: such an attempt only says why its cost is unknown."""
    if agent == 'claude-code' and not attempt['effort'] and attempt['unknown_cost_reason']:
        return 'max'
    return attempt['effort']


def same_check_lines(rows: Sequence[dict]) -> list[str]:
    """Name the check that all wrong answers to one of the finished tasks *rows* failed, if each of
    them passed most checks. A sentence that can be read in two ways does that too, and makes no
    task hard. An attempt that a limit cut off, or whose model refused, gave no answer."""
    from deepgym.cli_cases import on_one_line  # Every command loads this module.

    lines = []
    for row in rows:
        ended = [each for each in row['attempts'] if not (each['reason'] or each['truncated'])]
        wrong = [each for each in ended if not each['passed']]
        if len(wrong) < 2 or any(2 * each['checks_passed'] <= each['checks'] for each in wrong):
            continue
        by_all = set.intersection(*(set(each['failed_checks']) for each in wrong))
        same = [check for check in wrong[0]['failed_checks'] if check in by_all]
        if same and (word := _DIFFICULTY.get(row['band'])):
            name, given = map(on_one_line, same[0])
            first = f'{name} ({given})' if given else name
            which = f'checks: {first} and {len(same) - 1:,} more' if same[1:] else f'check: {first}'
            to = f' to {row["task_id"]}' if len(rows) > 1 else ''
            lines.append(
                f'Each of the {len(wrong)} wrong answers{to} failed the same {which}. Before you '
                f'call the gym {word}, see whether the task says clearly what it asks for there.'
            )
    return lines


def cut_off_line(rows: Sequence[dict]) -> str | None:
    """Say how many attempts at the finished tasks *rows* a limit cut off, None if it was none."""
    attempts = [attempt for row in rows for attempt in row['attempts']]
    cut = sum(attempt['truncated'] and attempt['passed'] is False for attempt in attempts)
    return f'{CUT_OFF}: {cut} of {len(attempts)} attempts' if cut else None


def no_verdict_lines(rows: Sequence[dict]) -> list[str]:
    """Say why attempts of the finished tasks *rows* got no verdict."""
    return _why('No verdict', rows, lambda attempt: attempt['score'] is None)


def ended_early_lines(rows: Sequence[dict]) -> list[str]:
    """Say why attempts of the finished tasks *rows* that something else than their model's last
    word ended are not solved. Of those that a limit cut off, :func:`cut_off_line` tells."""

    def failed(attempt: dict) -> bool:
        return attempt['score'] == 0 and bool(attempt['details']) and not attempt['truncated']

    return _why('Ended early and counted as not solved', rows, failed)


def _why(what: str, rows: Sequence[dict], holds: Callable[[dict], bool]) -> list[str]:
    """Say of how many attempts of *rows* *what* is true, as it *holds* of them, and why: each
    reason once. Of reasons that are :func:`~deepgym.case_text.alike`, the line gives the first and
    says so. It is the first line of an error, but the whole one of an E2B build."""
    # Imported here: every command loads this module.
    from deepgym.case_text import alike, written_out
    from deepgym.qa.evidence import first_line
    from deepgym.sandboxes.build_log import FAILED

    attempts = [attempt for row in rows for attempt in row['attempts']]
    whys = []
    for attempt in attempts:
        if holds(attempt):
            details = attempt['details'] or ''
            whole = details.startswith(FAILED)  # it ends with the end of the build log
            said = (details if whole else first_line(details)) or attempt['reason']
            lines = said.removeprefix('Not graded: ').splitlines()
            whys.append('\n'.join(map(written_out, lines)))
    return [
        f'{what} in {len(said)} of {len(attempts)} attempts'
        f'{", for example" if len(set(said)) > 1 else ""}: {said[0]}'
        for said in alike(whys)
    ]
