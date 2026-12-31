"""Read a run from what it left on disk, for :func:`deepgym.compare.compare`: the report of
``deepgym screen``, or recorded traces."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

from deepgym.compare import Attempt, attempts_from_traces, by_old_rule
from deepgym.exceptions import DeepGymError
from deepgym.json_reading import json_object
from deepgym.models import DIFFICULTIES, Environment, MultiTurnEnvironment
from deepgym.traces import Trace, is_trace_file, load_trace
from deepgym.traces.schema import environment_sha256

NO_LEVELS = 'no levels'
"""In the place of a level of effort, for a model that has none."""


class Side(NamedTuple):
    """What ran on one side of a comparison."""

    attempts: list[Attempt]
    models: tuple[str, ...]
    setup: dict[str, tuple[str, ...]]
    """What else it ran with, by its name: the agent, the sandbox, the version of DeepGym, and the
    effort that a screen asked for, which is empty if nothing tells it."""
    highest: bool = False
    """Whether a screen asked its model for the most effort that it has, whatever that is called."""


def read_side(path: Path) -> Side:
    """The run in *path*: a report of ``deepgym screen``, a folder of recorded traces, one of
    them, or a file of whole traces from ``deepgym traces export``.

    Raises:
        ValueError: If it holds none of these, a line of it is damaged, or the report is from a
            gate.
    """
    if path.is_dir():
        files = [file for file in sorted(path.glob('*.jsonl')) if is_trace_file(file)]
        if not files:
            raise ValueError(f'{path} has no trace files in it')
        return _from_traces([load_trace(file) for file in files])
    if is_trace_file(path):
        return _from_traces([load_trace(path)])
    lines = path.read_text(encoding='utf-8', errors='replace').rstrip('\n').split('\n')
    first = json_object(lines[0]) or {}
    if first.get('type') == 'header':
        return _from_screen(path, lines)
    if 'provenance' in first:
        return _from_traces([Trace.model_validate_json(line) for line in lines])
    raise ValueError(
        f'{path} is no report of `deepgym screen` (screen.jsonl) and holds no whole traces'
    )


def _from_traces(traces: Sequence[Trace]) -> Side:
    ran = [trace.provenance for trace in traces]
    models = {each.agent.model or each.agent.name for each in ran}
    setup = {
        'agent': {each.agent.name for each in ran},
        'effort': (),  # Not every trace tells its own.
        'sandbox': {each.provider for each in ran},
        'DeepGym': {each.deepgym_version for each in ran},
    }
    in_order = {what: tuple(sorted(found)) for what, found in setup.items()}
    return Side(attempts_from_traces(traces), tuple(sorted(models)), in_order)


def _from_screen(path: Path, lines: Sequence[str]) -> Side:
    header, *rows = map(json_object, lines)
    if None in rows:
        raise ValueError(f'{path}: line {rows.index(None) + 2} is damaged')
    if any(row['type'] == 'header' for row in rows):
        raise ValueError(f'{path} holds more than one report')
    if header['protocol'] != 'reward-spread':
        raise ValueError(
            f'{path} is from `deepgym screen --gate`, which stops a task at its first high reward, '
            'so its pass rates are too high to compare. Screen the tasks without --gate'
        )
    old = by_old_rule(header['deepgym_version'])
    tasks = [row for row in rows if row['type'] == 'task']
    attempts = [
        Attempt(
            key=row['task_id'],
            score=attempt['score'] or 0.0,
            has_verdict=attempt['score'] is not None,
            solved=attempt['passed'] is True,
            error_type=attempt['reason'],
            fingerprint=row['environment_sha256'],
            by_old_rule=old,
            truncated=attempt['truncated'],
        )
        for row in tasks
        for attempt in row['attempts']
    ]
    model = header['primary_model']
    agent = header['models'][model]
    # The head only says "maximum", which is another level for another model. An attempt with a
    # verdict names the one that it got, but for Claude Code with a login in a sandbox: that's max.
    # Codex names none if it's one that DeepGym doesn't know.
    unnamed = {'claude-code': 'max', 'codex': ''}.get(agent, NO_LEVELS)
    efforts = {
        attempt['effort'] or unnamed
        for row in tasks
        for attempt in row['attempts']
        if attempt['score'] is not None
    }
    setup = {
        'agent': (agent,),
        'effort': tuple(sorted(filter(None, efforts))),
        'sandbox': (header['provider'],),
        'DeepGym': (header['deepgym_version'],),
    }
    return Side(attempts, (model,), setup, header['sampling']['effort'] == 'maximum')


def gym_here(key: str) -> Environment | MultiTurnEnvironment | None:
    """The gym that an attempt's *key* names, if it lies here and can be read: a screen gives its
    folder or its name in the registry, a trace its name and variant. What a Python file defines is
    not looked up, as that would run the file, nor what lies below a folder that is no gym itself:
    the report can be from another machine."""
    from deepgym.registry import load_environment
    from deepgym.screen_tasks import resolve_screen_tasks

    try:
        if key.startswith('['):
            name, variant, *_ = json.loads(key)
            gym = load_environment(name, variant) if name else None
        elif _from_python(key) or ((folder := Path(key)).is_dir() and not _is_gym(folder)):
            gym = None
        else:
            gym = resolve_screen_tasks([key])[key]
        if gym:
            environment_sha256(gym)  # Reads the files that loading does not.
        return gym
    except (DeepGymError, OSError, ValueError, KeyError):
        return None


def _from_python(key: str) -> bool:
    """Whether an attempt's *key* names what a Python file defines, as ``FILE.py:NAME``."""
    return '.py:' in key


def _is_gym(folder: Path) -> bool:
    return any((folder / name).is_file() for name in ('task.md', 'task.toml'))


def with_any_difficulty(
    a: Sequence[Attempt], b: Sequence[Attempt]
) -> tuple[list[Attempt], list[Attempt], list[str], list[str]]:
    """*a* and *b*, but the attempts at one gym have one hash, whatever word for its difficulty it
    had, and the names of the gyms that had more than one. Somebody can write in what a screen
    measured before the next one runs, and that changes nothing of a run. That nothing else was
    changed, the gym itself tells, if it lies here (:func:`gym_here`) as it was in one of the runs.
    The names of those that do not come last: whether more than the word was changed is unknown."""
    found_a, found_b = ({(each.key, each.fingerprint) for each in side} for side in (a, b))
    hashes_of: defaultdict[str, set[str | None]] = defaultdict(set)
    for key, was in found_a | found_b:
        hashes_of[key].add(was)
    several = {key for key, hashes in hashes_of.items() if len(hashes) > 1}
    same: dict[str | None, str] = {}
    asked: list[str] = []
    for key in sorted(several | {key for key, _ in found_a ^ found_b}):
        gym = gym_here(key)
        if hasattr(gym, 'harbor_task'):  # Its word is in no hash.
            continue
        asked.append(key)
        ways = [gym] if gym else []
        if isinstance(gym, MultiTurnEnvironment):  # A screen lifts the step limit.
            ways.append(gym.model_copy(update={'max_steps': None}))
        for way in ways:
            words = [way.model_copy(update={'difficulty': word}) for word in DIFFICULTIES]
            hashes = [environment_sha256(each) for each in words]
            same |= dict.fromkeys(hashes, hashes[0])
    # Only now, as a copy of it that is still here tells the same.
    unknown = [key for key in asked if not hashes_of[key] & same.keys() and not _from_python(key)]
    one, other = (
        [
            each.model_copy(update={'fingerprint': same.get(each.fingerprint, each.fingerprint)})
            for each in side
        ]
        for side in (a, b)
    )
    had = {(same[was], was) for _, was in found_a | found_b if was in same}
    reworded = {one for one, count in Counter(one for one, _ in had).items() if count > 1}
    words = sorted({key for key, was in found_a if same.get(was) in reworded})
    return one, other, words, unknown


def with_names_of(a: Sequence[Attempt], b: Sequence[Attempt]) -> list[Attempt]:
    """*b*, but a task that *a* has under another name goes by that one. A screen names a folder by
    its path, which is another on the next machine. Their hash tells that the two are the same."""
    names_a, names_b = ({attempt.key for attempt in side} for side in (a, b))
    unpaired = [each for each in a if each.fingerprint and each.key not in names_b]
    elsewhere = {each.fingerprint: each.key for each in unpaired}
    return [
        attempt
        if attempt.key in names_a
        else attempt.model_copy(update={'key': elsewhere.get(attempt.fingerprint, attempt.key)})
        for attempt in b
    ]
