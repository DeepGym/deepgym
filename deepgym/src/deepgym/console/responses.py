"""Response classes the console's routes share."""

from __future__ import annotations

from fastapi.responses import JSONResponse

from deepgym.request_errors import ascii_json


class AsciiJSONResponse(JSONResponse):
    """JSON escaped to ASCII, so text that isn't valid Unicode (a lone surrogate) renders."""

    def render(self, content: object) -> bytes:
        """Serialize *content* as compact, ASCII-only JSON."""
        return ascii_json(content).encode('ascii')
