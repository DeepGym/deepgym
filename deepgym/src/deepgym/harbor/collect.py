"""A Harbor task's collect hooks, ``[[verifier.collect]]`` in task.toml: its own commands that run
on the agent's machine once the agent is done, before its outputs are taken. They write into files
what else the tests need, such as a diff or what a database holds.

As in Harbor, they run in their order, each within its own time, and the run goes on after one that
fails. What went wrong is said beside what the agent left of each output.
"""

from __future__ import annotations

import json
import math
import shlex
from collections.abc import Sequence
from typing import TYPE_CHECKING, NamedTuple

from pydantic import BaseModel, ConfigDict, Field, field_validator

from deepgym.case_text import written_out
from deepgym.exceptions import SandboxError
from deepgym.harbor.collect_runner import KEPT_BYTES, MARK
from deepgym.models import HarborConditions
from deepgym.sandboxes import ExecResult
from deepgym.sandboxes.image_variables import for_others
from deepgym.session import NoSuchUserError, SandboxBackend, _standalone, _vm_account

if TYPE_CHECKING:
    from deepgym.harbor.task import HarborTask

_MARGIN_S = 60
"""Seconds on top of the hooks' own limits: to start them, and to end what they left running."""


class CollectHook(BaseModel):
    """One ``[[verifier.collect]]`` table of a task.toml."""

    model_config = ConfigDict(extra='ignore', frozen=True)

    command: str
    service: str = Field(default='main', min_length=1)
    """The container it is for. DeepGym starts only the main one."""
    timeout_sec: float = Field(default=60, gt=0, allow_inf_nan=False)
    user: str | None = None
    """The account it runs as; None means the image's USER."""

    @field_validator('user', mode='before')
    @classmethod
    def number_as_text(cls, value: object) -> object:
        return str(value) if isinstance(value, int) else value


class _Account(NamedTuple):
    """The account of a hook."""

    drop: str
    """The command that root starts it with to become that account."""
    uid: int
    env: dict[str, str]


class _Report(BaseModel):
    """What became of a hook (see :func:`deepgym.harbor.collect_runner.run`)."""

    exit_code: int | None
    output: str
    size: int


def run_hooks(
    backend: SandboxBackend,
    task: HarborTask,
    conditions: HarborConditions,
    diagnostics: list[str],
) -> None:
    """Run the collect hooks of *task* on the agent's machine and end what they started. A script's
    agent is not stopped yet, so a hook can ask a server that it left running. That server ends
    after the last hook, if the agent's user then gets what hooks of other users wrote.

    Args:
        backend: The agent's sandbox.
        task: The task, with the image's USER in each hook that names none, where that is known.
        conditions: The agent's account and network. A hook gets the same network.
        diagnostics: Receives a text on each hook that failed or did not run.

    Raises:
        SandboxError: If the sandbox fails, or if the machine itself goes on into grading, and what
            the hooks started may still run there.
    """
    plan = [(hook, _account(backend, task, hook, conditions)) for hook in task.collect_hooks]
    ready = [(hook, account) for hook, account in plan if isinstance(account, _Account)]
    declared = task.resolved_artifacts(backend.workdir) if ready else None
    outputs = [path for path, _ in declared or ()]
    reports = iter(_run(backend, ready, conditions, outputs) if ready else [])
    for hook, account in plan:
        why = account if isinstance(account, str) else _failure(hook, next(reports))
        if why:
            diagnostics.append(f'The collect hook `{written_out(hook.command)}` {why}')
    if backend._agent_uid and any(account.uid != backend._agent_uid for _, account in ready):
        # The outputs are read as the agent's user, once nothing of that user runs.
        backend.stop_agent_processes()
        given = _given_back(backend._agent_uid, [backend.output_dir, *outputs])
        backend.exec_trusted(given, timeout=600)


def _given_back(agent: int, outputs: Sequence[str]) -> str:
    """Shell that makes *agent* the owner of *outputs* and lets it through the folders above them,
    as a hook can make one that is closed. An output that is not there is named when they are
    packed. So is one behind a link, which stays as it is: nothing is handed over from there."""
    return (
        f'for path in {shlex.join(outputs)}; do folder=${{path%/*}}; '
        '[ "$(realpath "$folder/")" = "${folder:-/}" ] || continue; '
        f'chown -hR {agent} "$path"; '
        'while [ "$folder" ]; do chmod a+x "$folder"; folder=${folder%/*}; done; done'
    )


def _account(
    backend: SandboxBackend, task: HarborTask, hook: CollectHook, conditions: HarborConditions
) -> _Account | str:
    """The account of *hook*, or why it does not run.

    It is the hook's own ``user`` or else the image's USER, as in Harbor, but for two cases. Where
    the machine itself goes on into grading, it is the agent's. And an isolated agent has an account
    that DeepGym made in place of the task's: a hook with the agent's ``user`` gets that one too,
    and one without a ``user`` runs as root, with the agent's home folder if the task names no user
    for the agent either.
    """
    if hook.service != 'main':
        return f'did not run: it is for the service {hook.service!r}, and DeepGym starts only main'
    agent = backend._agent_uid
    agents = hook.user == task.agent_user
    if (agents and hook.user) or (agent and conditions.snapshot_mode):
        return _Account(backend._agent_drop, agent, backend.command_env)
    try:
        uid, gid, home = _vm_account(backend._sandbox, hook.user or 'root')
    except NoSuchUserError as exc:
        return f'did not run: {exc}'
    env = for_others(backend.image_env) | backend._agent_env | ({} if agents else {'HOME': home})
    if uid == '0' and agent:
        # Git trusts a repository of another user only if root names that user here.
        env = {**env, 'SUDO_UID': str(agent)}
    return _Account(backend._drop_to(uid, gid, allow_sudo=True), int(uid), env)


def _run(
    backend: SandboxBackend,
    hooks: Sequence[tuple[CollectHook, _Account]],
    conditions: HarborConditions,
    outputs: Sequence[str],
) -> list[_Report | str]:
    """Run *hooks* one after the other, and return what became of each. One of root's can write
    over what the agent left at a path of *outputs* that its command names."""
    calls = [
        {
            'argv': [
                *shlex.split(account.drop),
                *('/usr/bin/env', '-i', '--'),
                *(f'{name}={value}' for name, value in account.env.items()),
                *('bash', '-c', hook.command),
            ],
            'cwd': backend.workdir,
            'timeout': hook.timeout_sec,
        }
        for hook, account in hooks
    ]
    network = '' if conditions.agent_network else backend._offline
    # In Harbor every account can write to the folder. It is the agent's, so that user opens it.
    opened = ''
    if any(account.uid not in (0, backend._agent_uid) for _, account in hooks):
        opened = f'{backend._agent_drop} chmod 777 {shlex.quote(backend.output_dir)}; '
    # Not one that root's hooks don't name: a server of the agent's may want to replace it.
    roots = [hook.command for hook, account in hooks if account.uid == 0]
    lent = [path for path in outputs if any(path in command for command in roots)]
    given = (str(backend._agent_uid), *lent, json.dumps(calls))
    ran = backend.exec_trusted(
        f'{opened}{network}{_standalone("harbor/collect_runner.py", *given)}',
        timeout=math.ceil(sum(hook.timeout_sec for hook, _ in hooks) + _MARGIN_S),
    )
    if ran.exit_code and conditions.snapshot_mode:
        raise SandboxError(f'What the collect hooks started may still run: {ran.output}')
    return _reports(ran, len(hooks))


def _reports(ran: ExecResult, count: int) -> list[_Report | str]:
    """The runner's reports on *count* hooks, or what is known instead of one that is missing."""
    lines = [line.removeprefix(MARK) for line in ran.output.splitlines() if line.startswith(MARK)]
    reports = [_Report.model_validate_json(line) for line in lines[:count]]
    missing = (
        'has no report. The program that runs the hooks ended with exit code '
        f'{ran.exit_code} and printed:\n{ran.output}'
    )
    return [*reports, *[missing] * (count - len(reports))]


def _failure(hook: CollectHook, report: _Report | str) -> str:
    """Why *hook* failed, with the end of what it printed. Empty if it did not."""
    if isinstance(report, str):
        return report
    if report.exit_code == 0:
        return ''
    if report.exit_code is None:
        what = f'was stopped at its limit of {hook.timeout_sec:g} s'
    else:
        what = f'ended with exit code {report.exit_code}'
    if not (said := report.output.strip()):
        return f'{what} and printed nothing'
    cut = f', the last {KEPT_BYTES:,} of {report.size:,} bytes' if report.size > KEPT_BYTES else ''
    return f'{what}. It printed{cut}:\n{said}'
