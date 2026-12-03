"""The answer both servers give a request that fails validation: FastAPI's 422, always as JSON.

FastAPI sends each refused input back in its answer. Its own renderer fails, as a 500, on an
input JSON can't hold as it is: a lone surrogate, NaN or an infinity (``1e400`` reads as one),
a body nested deeper than Python recurses, or one not sent as JSON whose bytes are not UTF-8.
"""

import json
from collections.abc import Sequence

from fastapi import Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError


def ascii_json(content: object) -> str:
    """Serialize *content* as compact JSON escaped to ASCII, so text that isn't valid Unicode
    (a lone surrogate) is still written.

    Raises:
        ValueError: *content* holds NaN or an infinity, which JSON has no number for.
        RecursionError: *content* is nested too deep to write.
    """
    return json.dumps(content, allow_nan=False, separators=(',', ':'))


def _body(errors: Sequence[dict[str, object]]) -> str:
    """Serialize *errors* as FastAPI's 422 body, compact and escaped to ASCII.

    Returns:
        The body text.

    Raises:
        ValueError: An input holds NaN or an infinity, which JSON has no number for, or bytes
            that are not UTF-8.
        RecursionError: An input is nested too deep to write.
    """
    return ascii_json({'detail': jsonable_encoder(errors)})


async def validation_error(_request: Request, exc: RequestValidationError) -> Response:
    """Answer a refused request as FastAPI does (422), without the inputs JSON can't hold.

    Text is escaped to ASCII, so an input that holds a lone surrogate is still sent back.
    When one holds NaN, an infinity or bytes that are not UTF-8, or is nested too deep to
    write, the errors go out without their ``input``: the type, place and message of each
    still say what was wrong.

    Args:
        _request: The refused request; unused.
        exc: Its validation errors.

    Returns:
        The 422 answer, JSON escaped to ASCII.
    """
    errors = exc.errors()
    try:
        body = _body(errors)
    except (ValueError, RecursionError):
        body = _body(
            [{key: value for key, value in error.items() if key != 'input'} for error in errors]
        )
    return Response(body, status_code=422, media_type='application/json')
