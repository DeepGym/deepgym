"""What an error says, for a result, a log, an answer or a printed line."""

from __future__ import annotations

import traceback


def error_text(exc: BaseException) -> str:
    """What *exc* says, without the credentials it repeats."""
    return _redacted(str(exc))


def error_trace() -> str:
    """The traceback of the error being handled, without the credentials it repeats."""
    return _redacted(traceback.format_exc())


def _redacted(said: str) -> str:
    # Imported here: the traces package loads the sessions, which use this module.
    from deepgym.traces.redacted import redact_error

    return redact_error(said)
