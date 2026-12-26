"""Send a CLI run's polls and host relay calls again when the sandbox provider loses one.

A provider can fail a call in transport and leave unknown whether it ran: E2B, for one, ends
a run with no verdict rather than run again a command that may have run (see
:mod:`deepgym.sandboxes.e2b.exec_record`), and its file calls drop now and then. Each poll the
host sends to supervise the CLI (see :mod:`deepgym.cli_runtime`) and each call the relay makes
in the sandbox (its part of a poll, the read of a request, a frame of a response; see
:mod:`deepgym.cli_relay`) has the same effect when it runs twice, so :func:`again` sends it
again instead. Nothing else comes here: the agent's own commands and the grader's are never
sent again once they may have run.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from typing import TypeVar

from deepgym._cli_worker import UNPOLLED_S
from deepgym.error_text import error_text
from deepgym.exceptions import (
    SandboxError,
    SandboxUnresponsiveError,
    is_infrastructure_failure,
)

logger = logging.getLogger(__name__)

RETRY_S = UNPOLLED_S / 2
"""How long after a call was first sent it may be sent again. The CLI supervisor of a run with
no deadline stops the CLI once its host goes UNPOLLED_S seconds without a poll: half of that
leaves the rest for the polls themselves."""
# The wait before the first resend; each later wait doubles, up to the longest.
_FIRST_WAIT_S = 0.5
_LONGEST_WAIT_S = 5.0

_T = TypeVar('_T')


def _named(exc: BaseException) -> str:
    return f'{type(exc).__name__}: {error_text(exc)}'


def again(
    what: str,
    call: Callable[[], _T],
    shown: Callable[[BaseException], str] = _named,
    *,
    until: float = math.inf,
) -> _T:
    """Return what *call* returns, sending it again while the sandbox provider fails it in
    transport (see :func:`~deepgym.exceptions.is_infrastructure_failure`) or lost it in a
    sandbox that is broken but may answer the next one
    (:class:`~deepgym.exceptions.SandboxUnresponsiveError`), waiting longer before each
    resend, none of which starts later than :data:`RETRY_S` seconds after the
    first send, or later than *until* on the :func:`time.monotonic` clock. The first resend
    logs a warning, naming *what* the call is, with the failure as *shown* gives it, and the
    later ones log at debug level.

    Raises:
        SandboxError: Chained to the last failure, which decides on a verdict as it would
            have alone, once the window runs out.
        Exception: Whatever else *call* raised, at once, and the provider's failure itself
            once no resend may start before *until*, as from a call sent once.
    """
    first, wait, sent = time.monotonic(), _FIRST_WAIT_S, 0
    while True:
        try:
            sent += 1
            return call()
        except Exception as exc:
            lost = is_infrastructure_failure(exc) or isinstance(exc, SandboxUnresponsiveError)
            if not lost or time.monotonic() + wait > until:
                raise
            if time.monotonic() + wait - first > RETRY_S:
                raise SandboxError(
                    f'The sandbox provider lost {what}, sent {sent} times in '
                    f'{time.monotonic() - first:.1f} s (a call it lost is sent again for up '
                    f'to {RETRY_S:g} s): {shown(exc)}'
                ) from exc
            log = logger.warning if sent == 1 else logger.debug  # one warning per lost call
            log('Sending %s again: the sandbox provider lost it (%s)', what, shown(exc))
            time.sleep(wait)
            wait = min(2 * wait, _LONGEST_WAIT_S)
