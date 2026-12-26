"""What E2B's daemon in a sandbox says of the process of a command."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, NamedTuple

from e2b import CommandExitException, NotFoundException

from deepgym.sandboxes.e2b.contact import QUESTION_S, no_answer
from deepgym.sandboxes.e2b.exec_output import runs

if TYPE_CHECKING:
    from e2b import Sandbox as E2BClient

# Seconds one request for the exit code of an ended process may take.
_CONNECT_S = 10


class UnknownEndError(Exception):
    """Why neither E2B nor the sandbox can say how a lost command ended."""


class End(NamedTuple):
    """A command's end as E2B reported it, while its output could still be arriving."""

    code: int | None
    """Its exit code, which E2B holds for 30 seconds only; None if E2B did not have it."""

    at: float
    """When E2B reported it, on ``time.monotonic()``'s clock."""


def reported_end(client: E2BClient, pid: int, record: str) -> End | None:
    """Return the end E2B reports of the script that keeps *record*, process *pid*, or None
    while it runs.

    Raises:
        ConnectionAbortedError: If E2B gives no answer: no news, which exec never reads as the
            SDK giving up.
    """
    try:
        code = state(client, pid, record)
    except UnknownEndError:  # it ended, and only its stream can still say how
        return End(None, time.monotonic())
    except Exception as exc:
        if no_answer(exc):
            raise ConnectionAbortedError(f'E2B gave no answer on whether it runs: {exc}') from exc
        raise
    return None if code is None else End(code, time.monotonic())


def find(client: E2BClient, record: str) -> int:
    """Return the id of the process E2B reports running the script that keeps *record*.

    Raises:
        UnknownEndError: If E2B reports none: it may have run and ended.
    """
    for process in client.commands.list(request_timeout=QUESTION_S):
        if runs(process, record):
            return process.pid
    raise UnknownEndError('E2B reports no such command running, so it may have run already')


def state(client: E2BClient, pid: int, record: str) -> int | None:
    """Return process *pid*'s exit code if E2B reports it ended, or None while it runs.

    Raises:
        UnknownEndError: If E2B no longer holds its exit code, or the id is another command's.
    """
    for process in client.commands.list(request_timeout=QUESTION_S):
        if process.pid == pid:
            if not runs(process, record):
                raise UnknownEndError(f'its process id {pid} belongs to another command now')
            return None
    try:
        return client.commands.connect(pid, timeout=_CONNECT_S).wait().exit_code
    except CommandExitException as exc:
        return exc.exit_code
    except NotFoundException as exc:
        raise UnknownEndError('E2B no longer holds its exit code') from exc
