"""Main FastAPI application for the DeepGym API."""

from __future__ import annotations

import asyncio
import logging
import os
import secrets
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

try:
    from fastapi import Depends, FastAPI, HTTPException, Security
    from fastapi.exceptions import RequestValidationError
    from fastapi.responses import JSONResponse
    from fastapi.security import APIKeyHeader
    from starlette.types import ASGIApp, Message, Receive, Scope, Send
except ImportError as _exc:
    raise ImportError(
        'FastAPI is required for the server. Install with: pip install "deepgym[server]"'
    ) from _exc

from deepgym import __version__
from deepgym.api.routes import health_router, sweep_sessions, sweep_sessions_forever, v1_router
from deepgym.error_text import error_trace
from deepgym.request_errors import validation_error

logger = logging.getLogger(__name__)

MAX_BODY_BYTES = 32 * 1024 * 1024
"""Largest request body accepted; a bigger one gets 413 before it is read into memory."""


class _LimitBodySize:
    """ASGI middleware that refuses request bodies over MAX_BODY_BYTES with 413.

    A declared Content-Length over the limit is refused before anything is read; a
    chunked body is counted as it arrives and refused once it passes the limit.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope['type'] != 'http':
            await self.app(scope, receive, send)
            return
        detail = f'Request body is over {MAX_BODY_BYTES} bytes'
        declared = dict(scope['headers']).get(b'content-length')
        if declared is not None and int(declared) > MAX_BODY_BYTES:
            await JSONResponse({'detail': detail}, status_code=413)(scope, receive, send)
            return
        read = 0

        async def receive_capped() -> Message:
            nonlocal read
            message = await receive()
            read += len(message.get('body', b''))
            if read > MAX_BODY_BYTES:
                raise HTTPException(status_code=413, detail=detail)
            return message

        await self.app(scope, receive_capped, send)


# ---------------------------------------------------------------------------
# API key authentication
# ---------------------------------------------------------------------------

api_key_header = APIKeyHeader(name='X-API-Key', auto_error=False)


def _is_no_auth() -> bool:
    """Return True when the operator has explicitly opted out of authentication.

    The opt-out is signalled by setting ``DEEPGYM_NO_AUTH=true`` (or ``1`` /
    ``yes``) in the environment.
    """
    return os.getenv('DEEPGYM_NO_AUTH', '').lower() in ('1', 'true', 'yes')


async def verify_api_key(api_key: str | None = Security(api_key_header)) -> None:
    """Validate the X-API-Key header against DEEPGYM_API_KEY env var.

    If ``DEEPGYM_NO_AUTH=true`` is set, all requests are allowed (dev mode).
    """
    if _is_no_auth():
        return  # Operator explicitly opted out of auth.
    expected = os.getenv('DEEPGYM_API_KEY', '')
    if not expected or not secrets.compare_digest(expected, api_key or ''):
        raise HTTPException(status_code=401, detail='Invalid API key')


# ---------------------------------------------------------------------------
# Local execution safety check
# ---------------------------------------------------------------------------


def _check_auth_config() -> None:
    """Refuse to start without authentication unless explicitly opted out.

    Require DEEPGYM_API_KEY for production. If the operator wants to run
    without auth (e.g. local development), they must set
    ``DEEPGYM_NO_AUTH=true`` or pass ``--no-auth``.
    """
    has_key = bool(os.getenv('DEEPGYM_API_KEY'))
    no_auth = _is_no_auth()

    if not has_key and not no_auth:
        logger.error(
            'DEEPGYM_API_KEY is not set. '
            'Set DEEPGYM_API_KEY for production, or set DEEPGYM_NO_AUTH=true '
            'for development.'
        )
        sys.exit(1)


def _check_local_exec_safety() -> None:
    """Refuse to start if local execution is enabled without explicit opt-in.

    When no Daytona backend is configured (local executor mode), the server
    can execute arbitrary code on the host. Require the operator to
    explicitly acknowledge this via --allow-local-exec or
    DEEPGYM_ALLOW_LOCAL_EXEC=true.
    """
    has_daytona = bool(os.getenv('DAYTONA_API_KEY'))
    if has_daytona:
        return  # Daytona sandboxes are configured; safe.

    allow_local = os.getenv('DEEPGYM_ALLOW_LOCAL_EXEC', '').lower() in (
        'true',
        '1',
        'yes',
    )
    if not allow_local:
        logger.error(
            'Running in local executor mode without Daytona sandboxes. '
            'This allows unauthenticated remote code execution on the host. '
            'To start the server anyway, pass --allow-local-exec or set '
            'DEEPGYM_ALLOW_LOCAL_EXEC=true in your environment.'
        )
        sys.exit(1)


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Run safety checks on startup and clean up on shutdown."""
    _check_auth_config()
    _check_local_exec_safety()

    if _is_no_auth():
        logger.warning(
            'DEEPGYM_NO_AUTH is set. The API is running without '
            'authentication. Do NOT expose this server to untrusted networks.'
        )

    # Eagerly create the client to fail fast on misconfig.
    from deepgym.api.deps import get_deepgym

    try:
        client = get_deepgym()
        if os.getenv('DAYTONA_API_KEY') and client._local_executor is not None:
            logger.error('DAYTONA_API_KEY set but client fell back to local mode')
            sys.exit(1)
    except Exception:
        logger.error('Failed to initialize DeepGym client\n%s', error_trace())
        sys.exit(1)

    sweeper = asyncio.create_task(sweep_sessions_forever())
    try:
        yield
    finally:
        sweeper.cancel()
        # Close every session so no sandbox outlives the server.
        await asyncio.to_thread(sweep_sessions, 0)


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------

app = FastAPI(
    title='DeepGym API',
    description='RL training and evaluation infrastructure',
    version=__version__,
    lifespan=_lifespan,
)

app.add_middleware(_LimitBodySize)
app.add_exception_handler(RequestValidationError, validation_error)
app.include_router(health_router)
app.include_router(v1_router, dependencies=[Depends(verify_api_key)])
