"""What an error says, for a result, a log, an answer or a printed line."""

from __future__ import annotations

import logging
import traceback

from deepgym.case_text import without_numbers

_warned: dict[tuple[str, ...], object] = {}
"""What :func:`warn_once` has said."""


def error_text(exc: BaseException) -> str:
    """What *exc* says, without the credentials it repeats."""
    return _redacted(str(exc))


def once(said: str, told: set[str]) -> str:
    """*said*, the error of one run of a batch, for the log: whole, or only its first line if *told*
    has one that differs in numbers only. A batch on a broken image fails so in every run."""
    if (like := without_numbers(said)) in told:
        return said.partition('\n')[0]
    told.add(like)
    return said


def warn_once(logger: logging.Logger, message: str, *values: str) -> None:
    """Log a warning once in this process, however many runs find the same at once."""
    mine = object()
    if _warned.setdefault((message, *values), mine) is mine:  # atomic
        logger.warning(message, *values)


def error_trace() -> str:
    """The traceback of the error being handled, without the credentials it repeats."""
    return _redacted(traceback.format_exc())


def _redacted(said: str) -> str:
    # Imported here: the traces package loads the sessions, which use this module.
    from deepgym.traces.redacted import redact_error

    return redact_error(said)
