"""Send the host relay's own sandbox calls again when the sandbox provider loses one.

A provider can fail a call in transport and leave unknown whether it ran: E2B, for one, ends
a run with no verdict rather than run again a command that may have run (see
:mod:`deepgym.sandboxes.e2b.exec_record`), and its file calls drop now and then. Each call the
relay makes in the sandbox (its part of a poll, the read of a request, a frame of a response)
has the same effect when it runs twice (see :mod:`deepgym.cli_relay`), so :func:`again` sends
it again instead. Nothing else comes here: the agent's own commands and the grader's are never
sent again once they may have run.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import TypeVar

from deepgym._cli_worker import UNPOLLED_S
from deepgym.exceptions import SandboxError, is_infrastructure_failure

logger = logging.getLogger(__name__)

RETRY_S = UNPOLLED_S / 2
"""How long after a relay call was first sent it may be sent again. The relay's part of a poll
rides on the run's poll, and the CLI supervisor of a run with no deadline stops the CLI once
its host goes UNPOLLED_S seconds without one: half of that leaves the rest for the polls
themselves."""
# The wait before the first resend; each later wait doubles, up to the longest.
_FIRST_WAIT_S = 0.5
_LONGEST_WAIT_S = 5.0

_T = TypeVar('_T')


def _named(exc: BaseException) -> str:
    return f'{type(exc).__name__}: {exc}'


def again(what: str, call: Callable[[], _T], shown: Callable[[BaseException], str] = _named) -> _T:
    """Return what *call* returns, sending it again while the sandbox provider fails it in
    transport (see :func:`~deepgym.exceptions.is_infrastructure_failure`), waiting longer
    before each resend, none of which starts later than :data:`RETRY_S` seconds after the
    first send. Each resend is logged, naming *what* the call is, with the failure as
    *shown* gives it.

    Raises:
        SandboxError: Chained to the last failure, so no verdict, once the window runs out.
        Exception: Whatever else *call* raised, at once.
    """
    first, wait, sent = time.monotonic(), _FIRST_WAIT_S, 0
    while True:
        try:
            sent += 1
            return call()
        except Exception as exc:
            if not is_infrastructure_failure(exc):
                raise
            if time.monotonic() + wait - first > RETRY_S:
                raise SandboxError(
                    f'The sandbox provider lost {what}, sent {sent} times in '
                    f'{time.monotonic() - first:.1f} s (the relay sends a call again for up '
                    f'to {RETRY_S:g} s): {shown(exc)}'
                ) from exc
            logger.warning(
                'The relay sends %s again: the sandbox provider lost it (%s)', what, shown(exc)
            )
            time.sleep(wait)
            wait = min(2 * wait, _LONGEST_WAIT_S)
