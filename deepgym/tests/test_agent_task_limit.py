"""A sandbox whose own process limit is under the agent's is refused when the session
starts, not left to fail every command the agent runs."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

import deepgym.session as session_module
from deepgym.exceptions import SandboxError
from deepgym.models import Environment, MultiTurnEnvironment
from deepgym.session import AGENT_TASKS, SandboxBackend, Session
from deepgym.session_env import as_session_env
from tests.test_sandboxes import _USERS, FakeSandbox

STOPPED = as_session_env(Environment(task='t', verifier_code='return True\n'))
SERVICE = MultiTurnEnvironment(task='t', final_verifier_code='print(1)')
# /proc/self/limits as Linux writes it, cut to its header and the line read here.
LIMITS = (
    'Limit                     Soft Limit           Hard Limit           Units     \n'
    'Max processes             {soft}                 {hard}                 processes \n'
)


def _session(env: MultiTurnEnvironment, limit: str | None) -> Session:
    """A session on a stand-in sandbox whose setup reported *limit* (None: no line)."""
    users = _USERS[1] if limit is None else f'task-limit {limit}\n{_USERS[1]}'
    box = FakeSandbox(True, [('useradd', users)])
    session = Session(env, SandboxBackend(box))
    (setup,) = [command for command in box.commands if 'useradd' in command]
    assert session_module._READ_TASK_LIMIT in setup
    return session


@pytest.mark.parametrize(
    ('env', 'limit', 'refused'),
    [
        (STOPPED, str(AGENT_TASKS - 1), True),
        (STOPPED, str(AGENT_TASKS), False),
        (STOPPED, 'unlimited', False),
        (STOPPED, '-', False),
        (STOPPED, None, False),
        (SERVICE, '1', False),  # its agent sets no limit
    ],
)
def test_a_lower_sandbox_limit_is_refused_at_start(
    env: MultiTurnEnvironment, limit: str | None, refused: bool
) -> None:
    with _session(env, limit) as session:
        if refused:
            with pytest.raises(SandboxError, match=f'at most {limit} processes'):
                session.start()
        else:
            session.start()


@pytest.mark.parametrize(
    ('soft', 'hard', 'reported'),
    [('256', '3741', 'task-limit 3741'), ('3741', 'unlimited', 'task-limit unlimited')],
)
def test_setup_reads_the_hard_limit(tmp_path: Path, soft: str, hard: str, reported: str) -> None:
    """The hard limit, not the soft one: the agent's ulimit -u may raise its soft limit up
    to the hard one."""
    limits = tmp_path / 'limits'
    limits.write_text(LIMITS.format(soft=soft, hard=hard), encoding='ascii')
    script = session_module._READ_TASK_LIMIT.replace('/proc/self/limits', str(limits))

    read = subprocess.run(['sh', '-c', f'set -eu\n{script}'], capture_output=True, text=True)

    assert (read.returncode, read.stdout.strip()) == (0, reported)


def test_setup_goes_on_where_limits_cant_be_read(tmp_path: Path) -> None:
    script = session_module._READ_TASK_LIMIT.replace('/proc/self/limits', str(tmp_path / 'no'))

    read = subprocess.run(['sh', '-c', f'set -eu\n{script}'], capture_output=True, text=True)

    assert (read.returncode, read.stdout.strip()) == (0, 'task-limit -')
