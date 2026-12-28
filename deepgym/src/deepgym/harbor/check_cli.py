"""``deepgym check`` on a Harbor task folder with ``--mode e2b``: check the task (see
:mod:`deepgym.harbor.task_check`) and its approval, and print one line for it."""

from __future__ import annotations

from pathlib import Path

from deepgym.factory.approval import approval_check
from deepgym.harbor.environment import HarborEnvironment
from deepgym.harbor.grade_gym import GradeGym
from deepgym.harbor.settings import SERVICES_OUT_OF_REACH, tests_apart
from deepgym.harbor.task_check import check_task
from deepgym.qa.report import QACheck, QAStatus, overall


def run(folder: Path, logs: Path | None) -> QAStatus:
    """Check the Harbor task in *folder* on E2B, and its approval as other modes do, and
    print one line for it with both scores, the details of each check that did not pass,
    where the logs are, then the ids of the sandboxes and templates deleted and of the
    templates kept, which an error or Ctrl-C prints too.

    Args:
        folder: The task folder, which holds task.toml.
        logs: The folder for the logs; None for ``~/.deepgym/checks/<task>``.

    Returns:
        The checks' combined result, or 'inconclusive' for a pass when something could not be
        deleted.
    """
    env = HarborEnvironment.from_dir(folder.resolve())
    log_dir = logs or Path.home() / '.deepgym' / 'checks' / env.name
    gym = GradeGym('e2b')
    checks, cleanup = gym.run_then_clean_up(lambda: check_task(env, gym, log_dir))
    checks.append(approval_check(folder))
    status = overall(check.status for check in checks)
    unpassed = {
        check.name: f'  {check.name}: {check.details}' for check in checks if not check.passed
    }
    if 'reference_passes' in unpassed and tests_apart(env.harbor_task):
        unpassed['reference_passes'] += f'\n  {SERVICES_OUT_OF_REACH}'
    print(_line(env.name, status, checks), *unpassed.values(), f'Logs: {log_dir}', sep='\n')
    print(*cleanup.lines(), sep='\n')
    return 'inconclusive' if cleanup.not_deleted and status == 'pass' else status


def _line(task: str, status: QAStatus, checks: list[QACheck]) -> str:
    """The task, its result, then the reference's and the empty answer's scores ('-' for a
    run without one), or that no image was built."""
    scores = {check.name: check.score for check in checks}
    if 'empty_fails' not in scores:
        return f'{task}: {status.upper()}  image not built'
    reference, empty = (_score(scores[name]) for name in ('reference_passes', 'empty_fails'))
    return f'{task}: {status.upper()}  reference {reference}, empty {empty}'


def _score(score: float | None) -> str:
    return '-' if score is None else f'{score:.2f}'
