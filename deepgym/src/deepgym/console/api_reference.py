"""The API reference page: Swagger UI, set up so the calls tried from it reach the API.

The page holds the launch token, as the UI's pages do, so it runs no code but its own setup
script and one Swagger UI release. That release's two files come from a CDN, each pinned by
version and by hash: a browser refuses a file whose bytes differ. The page's policy allows no
other script or stylesheet and no connection to another origin.
"""

from __future__ import annotations

import base64
import hashlib

from fastapi import Request
from fastapi.responses import HTMLResponse

from deepgym.console.security import TOKEN_HEADER, TOKEN_META, with_token

# To move to another release, hash these two files of its npm package (swagger-ui-dist):
#   openssl dgst -sha384 -binary FILE | openssl base64 -A
_SWAGGER_UI = 'https://cdn.jsdelivr.net/npm/swagger-ui-dist@5.36.0'
_SCRIPT_URL = f'{_SWAGGER_UI}/swagger-ui-bundle.js'
_SCRIPT_HASH = 'sha384-fUpRgC19yPykTqzdrUbdAg8NTiu16NEKf9U12J+IJWCg8/1mEI8f2+PEIz60Wyd+'
_STYLE_URL = f'{_SWAGGER_UI}/swagger-ui.css'
_STYLE_HASH = 'sha384-z/AtSaOHGn5MJ5auAHXUypohywlIWLBZo1jeGmhdpVIbCnFhxAH92cwdV41oyINc'

# Swagger UI runs each call it is about to make through requestInterceptor. Only calls back to
# this server get the token, so it never leaves for another origin. A write without a body gets
# the content type require_console_access asks of every write. showMutatedRequest is off so the
# curl box shows a call as it was before that, without the token: a command copied from the page
# and pasted elsewhere gives nothing away. validatorUrl is off so the page asks no other site
# about this server's schema.
_SETUP = f"""
SwaggerUIBundle({{
    url: '/openapi.json',
    dom_id: '#swagger-ui',
    deepLinking: true,
    showExtensions: true,
    showCommonExtensions: true,
    showMutatedRequest: false,
    validatorUrl: null,
    requestInterceptor: (call) => {{
        if (new URL(call.url, location.href).origin !== location.origin) return call
        const headers = call.headers
        headers['{TOKEN_HEADER}'] = document.querySelector('meta[name="{TOKEN_META}"]').content
        if (['POST', 'PUT', 'PATCH'].includes(call.method)) {{
            headers['Content-Type'] ??= 'application/json'
        }}
        return call
    }},
}})
"""
_PAGE = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>API reference · DeepGym</title>
<link rel="icon" href="/favicon.ico">
<link rel="stylesheet" href="{_STYLE_URL}" integrity="{_STYLE_HASH}" crossorigin="anonymous">
</head>
<body>
<div id="swagger-ui"></div>
<script src="{_SCRIPT_URL}" integrity="{_SCRIPT_HASH}" crossorigin="anonymous"></script>
<script>{_SETUP}</script>
</body>
</html>
""".encode()
_SETUP_HASH = base64.b64encode(hashlib.sha256(_SETUP.encode()).digest()).decode()
_POLICY = '; '.join(
    (
        "default-src 'none'",
        f"script-src {_SCRIPT_URL} 'sha256-{_SETUP_HASH}'",
        f'style-src {_STYLE_URL}',
        "img-src 'self' data:",
        "connect-src 'self'",
        "base-uri 'none'",
        "form-action 'none'",
        "frame-ancestors 'none'",
    )
)


def api_reference(request: Request) -> HTMLResponse:
    """Serve the API reference with the launch token in it, never cached or framed.

    Args:
        request: The call.

    Returns:
        The page, with the policy that keeps it to its own script and the pinned files.
    """
    return HTMLResponse(
        with_token(_PAGE, request.app.state.token),
        headers={'Cache-Control': 'no-store', 'Content-Security-Policy': _POLICY},
    )
