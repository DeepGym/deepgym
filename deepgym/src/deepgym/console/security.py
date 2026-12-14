"""Guards that keep other websites from driving the console through the user's browser.

The console has no login. Every API call must carry a per-launch token that only
the served HTML holds; other origins can't read that HTML, and the custom header
forces a CORS preflight the console never answers (it has no CORS middleware).
Writes must also come from the console's own origin and carry JSON bodies.
"""

from __future__ import annotations

import hmac
import os
import re
from collections.abc import Mapping
from html import escape
from pathlib import Path
from typing import Annotated

from fastapi import Depends, HTTPException, Request, Response, status
from fastapi.security import APIKeyHeader
from fastapi.staticfiles import StaticFiles
from starlette.responses import FileResponse
from starlette.types import Scope

from deepgym.console.account import account_meta

TOKEN_HEADER = 'X-DeepGym-Token'
TOKEN_META = 'deepgym-token'
_WRITES = frozenset({'POST', 'PUT', 'PATCH', 'DELETE'})
_BODY_WRITES = frozenset({'POST', 'PUT', 'PATCH'})
# Names the header in the OpenAPI schema. It refuses nothing: require_console_access does.
_launch_token = APIKeyHeader(
    name=TOKEN_HEADER,
    scheme_name='LaunchToken',
    auto_error=False,
    description=(
        'The launch token: the value of DEEPGYM_CONSOLE_TOKEN when `deepgym console` '
        'started, else a random one written into each page it serves.'
    ),
)


def require_console_access(
    request: Request, sent: Annotated[str | None, Depends(_launch_token)] = None
) -> None:
    """Reject API calls without the launch token, cross-origin writes and non-JSON bodies.

    Args:
        request: The call.
        sent: The token in its X-DeepGym-Token header, if it has one.

    Raises:
        HTTPException: 403 for a missing or wrong token or a foreign Origin,
            415 for a write whose body isn't JSON.
    """
    if not hmac.compare_digest((sent or '').encode(), request.app.state.token.encode()):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f'Missing or wrong {TOKEN_HEADER}; reload the page.',
        )
    if request.method not in _WRITES:
        return
    origin = request.headers.get('origin')
    own_origin = f'{request.url.scheme}://{request.headers.get("host", "")}'
    if origin is not None and origin != own_origin:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail='Cross-origin writes are not allowed.'
        )
    content_type = request.headers.get('content-type', '').split(';')[0].strip().lower()
    if request.method in _BODY_WRITES and content_type != 'application/json':
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail='Send JSON with Content-Type: application/json.',
        )


def with_meta(page: bytes, meta: Mapping[str, str]) -> bytes:
    """Return the HTML *page* with a meta tag for each name in *meta* before its first </head>."""
    tags = ''.join(
        f'<meta name="{name}" content="{escape(value)}"/>' for name, value in meta.items()
    )
    return re.sub(
        rb'</head>', lambda end: tags.encode() + end[0], page, count=1, flags=re.IGNORECASE
    )


def page_headers(*rules: str) -> dict[str, str]:
    """Return the headers of an HTML page: never cached, and never shown in a frame.

    A page holds the launch token and acts on the user's clicks, so no site, this one
    included, may draw it inside a frame and steer those clicks.

    Args:
        rules: The page's own content security policy rules, if it has any.

    Returns:
        The headers. The frame rule comes first in the policy: a browser keeps the first
        rule of a kind, so none of *rules* can replace it. X-Frame-Options repeats it for
        a browser that reads only that header.
    """
    return {
        'Cache-Control': 'no-store',
        'Content-Security-Policy': '; '.join(("frame-ancestors 'none'", *rules)),
        'X-Frame-Options': 'DENY',
    }


class TokenedStaticFiles(StaticFiles):
    """The UI's static export, with the launch token and the names of the account the
    console runs as (see :mod:`deepgym.console.account`) written into every HTML page."""

    def __init__(self, directory: Path, token: str) -> None:
        super().__init__(directory=directory, html=True)
        self._meta = {**account_meta(), TOKEN_META: token}

    async def get_response(self, path: str, scope: Scope) -> Response:
        """Serve as StaticFiles does, with its 404.html fallback going through file_response."""
        response = await super().get_response(path, scope)
        if isinstance(response, FileResponse) and response.status_code == 404:
            return self.file_response(response.path, response.stat_result, scope, 404)
        return response

    def file_response(
        self,
        full_path: str | os.PathLike[str],
        stat_result: os.stat_result,
        scope: dict,
        status_code: int = 200,
    ) -> Response:
        """Serve HTML with the meta tags before its first </head>, never cached or framed."""
        if not str(full_path).lower().endswith(('.html', '.htm')):
            return super().file_response(full_path, stat_result, scope, status_code)
        return Response(
            with_meta(Path(full_path).read_bytes(), self._meta),
            status_code=status_code,
            media_type='text/html',
            headers=page_headers(),
        )
