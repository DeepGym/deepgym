"""What the commands do with the name of a set, which stands for every environment in it."""

from __future__ import annotations

import shlex
from collections.abc import Sequence
from pathlib import Path

from deepgym.cli_mode import warn_before_local_runs
from deepgym.core import DeepGym
from deepgym.factory.check import check_env, lint_env
from deepgym.factory.slips import slips
from deepgym.harbor import check_cli
from deepgym.qa.evidence import first_line
from deepgym.qa.outage import QAClient
from deepgym.qa.report import QACheck, QAStatus, format_check, overall
from deepgym.registry import (
    UnknownEnvironmentError,
    environment_dir,
    load_environment_dir,
    refuse_no_gym,
)

_NAMED = 20
"""How many environments of a set an error names. An imported benchmark can have 1,140."""


def name_one(name: str, members: Sequence[str | Path]) -> str:
    """Ask for one of the *members* of the set *name*, for a command that takes one environment."""
    said = f'{name} is a set of {len(members)} environments, and an answer is scored on one. '
    said += f'Name one of them: {", ".join(map(str, members[:_NAMED]))}'
    if more := len(members[_NAMED:]):
        said += f' and {more} more (deepgym list --examples names them all)'
    return said


def not_run(targets: Sequence[str | Path]) -> str:
    """Name the *targets* left out once the sandbox provider did not work."""
    names = ', '.join(map(str, targets))
    return f'Not run, since the sandbox provider does not work: {names} ({len(targets)})'


def check_set(names: Sequence[str], mode: str, logs: Path | None) -> QAStatus:
    """Check each registered environment of *names* and print a line for it, then the worst of
    their results, which is also returned."""
    dg = DeepGym(mode=mode)
    warn_before_local_runs(dg, names)
    width = max(map(len, names))
    rows: list[QACheck] = []
    for name in names:
        asking = QAClient(dg)
        rows.append(row := _row(name, asking, logs))
        print(format_check(row, width), flush=True)
        if asking.provider_down:
            break
    result = overall(row.status for row in rows)
    print(f'\nresult: {result.upper()}')
    if unrun := names[len(rows) :]:
        print(not_run(unrun))
    first = next(row.name for row in rows if row.status == result)
    print(f'Every check and warning of one: deepgym check {shlex.quote(first)} --mode {mode}')
    return result


def _row(name: str, dg: QAClient, logs: Path | None) -> QACheck:
    """The checks of environment *name* as one. It says the first that did not pass and how many
    more did not, or else how many passed and what the last says: how many cases a run has, or
    that a Harbor task only loads here. Then how many warnings there are. One that can't be
    checked here is undecided: a skip would leave the set's result a pass."""
    try:
        folder = environment_dir(name)
        if dg.backend == 'e2b' and (folder / 'task.toml').is_file():
            status = check_cli.run(folder, logs and logs / name)
            if status == 'inconclusive':
                dg.is_down(load_environment_dir(folder))
            return QACheck(name=name, status=status, details='in full above')
        refuse_no_gym(folder)
        checks = check_env(folder, dg)
        warnings = [*slips(folder, checks, dg), *lint_env(folder)]
    except (ValueError, OSError) as exc:  # its folder is gone or empty, or its task does not load
        status = 'inconclusive' if isinstance(exc, UnknownEnvironmentError) else 'fail'
        return QACheck(name=name, status=status, details=first_line(str(exc)))
    status = overall(check.status for check in checks)
    if status in ('fail', 'inconclusive'):
        shown, *more = [check for check in checks if check.status == status]
    else:
        shown, more = checks[-2], []  # the last before the approval
    said = f'{shown.name}: {shown.reason or first_line(shown.details)}'
    if status == 'pass':
        passed = sum(check.passed for check in checks)
        said = f'{passed} {"check" if passed == 1 else "checks"} passed; {said}'
    if more:
        said += f' (and {len(more)} more)'
    if warnings:
        said += f' (warnings: {len(warnings)})'
    status = 'inconclusive' if status == 'skip' else status
    return QACheck(name=name, status=status, details=said)
