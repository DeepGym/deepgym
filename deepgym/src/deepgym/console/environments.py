"""Environment routes: the registry with filters, one environment in full, and its leaderboard."""

from __future__ import annotations

import logging
from collections.abc import Sequence

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic_core import PydanticSerializationError

from deepgym.console.deps import RunStoreDep, TraceIndexDep, strict_query
from deepgym.console.leaderboard import environment_leaderboard, recorded_names
from deepgym.console.schemas import EnvironmentDetail, EnvironmentSummary, EnvKind, Leaderboard
from deepgym.console.yours import is_yours, one_list, ran
from deepgym.models import Environment, MultiTurnEnvironment
from deepgym.registry import (
    ENTRY_FIELDS,
    entry_label,
    list_environments,
    load_environment,
    registered_entry,
)
from deepgym.traces import EnvFingerprint

logger = logging.getLogger(__name__)

router = APIRouter(prefix='/environments', tags=['environments'])

_KINDS: dict[str, EnvKind] = {'computer-use': 'computer-use', 'multi-turn': 'multi-turn'}
# The fields of a trace's EnvFingerprint that an environment's detail gives for its files.
_HASH_FIELDS = {
    'environment_sha256',
    'task_sha256',
    'verifier_sha256',
    'step_verifier_sha256',
    'reference_sha256',
}


def summarize(entry: dict, recorded: Sequence[str]) -> EnvironmentSummary:
    """Build a table row from a registry entry; coding and tool-use envs are single-turn.

    Args:
        entry: The registry entry, or the fields that stand in for one.
        recorded: The names records use for the environment
            (:func:`~deepgym.console.leaderboard.recorded_names`).

    Returns:
        The row.
    """
    env_type = str(entry.get('type', 'coding'))
    return EnvironmentSummary(
        id=entry_label(entry),
        name=_title(entry),
        recorded_names=list(recorded),
        kind=_KINDS.get(env_type, 'single-turn'),
        type=env_type,
        difficulty=str(entry.get('difficulty', 'medium')),
        domain=str(entry.get('domain', 'coding')),
        family=str(entry.get('family', '')),
        tags=[str(tag) for tag in entry.get('tags', [])],
        variants=int(entry.get('variants', 1)),
    )


def gym_titles() -> dict[str, str]:
    """Return each registered environment's title by each name records use for it (its
    ``recorded_names``), so a record can be shown under the title of the gym it is of."""
    entries = list_environments()
    labels = [entry_label(entry) for entry in entries]
    names = recorded_names(labels)
    return {name: _title(entry) for entry, label in zip(entries, labels) for name in names[label]}


def _title(entry: dict) -> str:
    """The title of the environment of registry *entry*: its name, or its id without one."""
    return str(entry.get('name') or entry_label(entry))


def _row(
    name: str, env: Environment | MultiTurnEnvironment, entry: dict | None
) -> EnvironmentSummary:
    """Build the row of loaded environment *name*: its registry *entry*'s, or for one no
    entry names, a row from its own fields, named among the registered ones as one more."""
    registered = [entry_label(listed) for listed in list_environments()]
    if entry is None:
        entry = {'path': name, **env.model_dump(include=ENTRY_FIELDS)}
        registered.append(entry_label(entry))
    return summarize(entry, recorded_names(registered)[entry_label(entry)])


def load_or_404(name: str, variant: int = 0) -> Environment | MultiTurnEnvironment:
    """Load registry environment *name*.

    Raises:
        HTTPException: 404 if there is none by that name.
    """
    try:
        return load_environment(name, variant=variant)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


def reference_solution(env: Environment | MultiTurnEnvironment) -> str | None:
    """Return *env*'s reference solution, if it is single-turn and has one."""
    return env.reference_solution if isinstance(env, Environment) else None


@router.get('', response_model=list[EnvironmentSummary])
def list_envs(
    traces: TraceIndexDep,
    runs: RunStoreDep,
    domain: str | None = None,
    difficulty: str | None = None,
    kind: EnvKind | None = None,
) -> list[EnvironmentSummary]:
    """List your registry environments (:mod:`deepgym.console.yours`) matching every given
    filter."""
    with one_list:
        entries = list_environments()
        names = recorded_names([entry_label(entry) for entry in entries])
        gyms_ran = ran(traces, runs)
        rows = [
            summarize(entry, names[entry_label(entry)])
            for entry in entries
            if is_yours(entry, names[entry_label(entry)], gyms_ran)
        ]
    return [
        row
        for row in rows
        if domain in (None, row.domain)
        and difficulty in (None, row.difficulty)
        and kind in (None, row.kind)
    ]


# ponytail: any path ending in /leaderboard is this route, so the detail of an environment whose
# own id ends in /leaderboard can't be read. If one turns up, leave a path that is a registered
# id to the detail route.
@router.get(
    '/{name:path}/leaderboard',
    response_model=Leaderboard,
    dependencies=[Depends(strict_query())],
)
def get_env_leaderboard(name: str, traces: TraceIndexDep, runs: RunStoreDep) -> Leaderboard:
    """Rank every solver that attempted one environment.

    Declared before the detail route, whose path matches this one too. It answers for
    every name that route loads, for the environment that route answers with: a name the
    loader takes for a registered environment (its id in any case, its folder, the path of
    its folder) is that environment. Any other name is a gym outside the registry, with
    the attempts that name it.

    Raises:
        HTTPException: 404 if the detail route does not load *name*, with its text.
    """
    load_or_404(name)  # Only for the detail route's answer to a name it does not load.
    entry = registered_entry(name)
    environment = name if entry is None else entry_label(entry)
    registered = [entry_label(listed) for listed in list_environments()]
    scan = traces.scan()
    every_run = runs.page({}, 0, None).runs
    rows = environment_leaderboard(environment, registered, scan.traces, every_run)
    return Leaderboard(rows=rows, unreadable_traces=scan.unreadable)


@router.get('/{name:path}', response_model=EnvironmentDetail)
def get_env(name: str, variant: int = Query(0, ge=0)) -> EnvironmentDetail:
    """Return an environment's task, verifier source, reference, metadata and file hashes.

    A single-turn env's reference is a solution; a multi-turn or computer-use env's is a
    scripted episode, shown with the actions its agent may take and its step limit. The
    hashes are those a trace of this variant records, made by the same function; an
    environment that can't be hashed (a file in a Harbor task's build folder can't be
    read, say) has none.
    """
    env = load_or_404(name, variant)
    entry = registered_entry(name)
    if entry is not None and entry_label(entry) != name:
        # Another name of a registered environment: answer as under its id.
        # ponytail: such a name loads twice; find the entry first if the detail gets slow.
        env = load_or_404(entry_label(entry), variant)
    summary = _row(name, env, entry)
    if isinstance(env, Environment):
        verifier, session = env.verifier_source, {}
    else:
        verifier = env.final_verifier_code
        session = {
            'reference_actions': env.reference_actions,
            'allowed_actions': sorted(env.allowed_actions),
            'max_steps': env.max_steps,
        }
    reference = reference_solution(env)
    try:
        hashes = EnvFingerprint.of(env, reference=reference).model_dump(include=_HASH_FIELDS)
    except PydanticSerializationError as exc:
        # The serializer's own error, without pydantic's wrapper.
        logger.warning('Cannot hash environment %s: %s', name, exc.__cause__ or exc)
        hashes = {}
    return EnvironmentDetail(
        **summary.model_dump(),
        variant=variant,
        task=env.task,
        verifier=verifier,
        reference=reference,
        metadata=entry or {},
        **session,
        **hashes,
    )
