"""The console app: a JSON API under /api plus the built UI from ./static or a given folder."""

from __future__ import annotations

import logging
import os
import secrets
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path

try:
    from fastapi import APIRouter, Depends, FastAPI, Request, Response
    from fastapi.exceptions import RequestValidationError
    from fastapi.responses import PlainTextResponse
    from fastapi.staticfiles import StaticFiles
    from starlette.middleware.trustedhost import TrustedHostMiddleware
except ImportError as _exc:
    raise ImportError(
        'FastAPI is required for the DeepGym UI. Install with: pip install "deepgym[server]"'
    ) from _exc

from deepgym import __version__
from deepgym.console import (
    attempts,
    builds,
    calibration,
    datasets,
    environments,
    episodes,
    glossary,
    jobs,
    labels,
    qa,
    queues,
    runs,
    sandboxes,
    scans,
    tasksets,
    trace_files,
    trace_qa,
    traces,
    unregistered,
)
from deepgym.console.api_reference import SWAGGER_UI_DIR, SWAGGER_UI_URL, api_reference
from deepgym.console.datasets import DEFAULT_DATASETS_DIR
from deepgym.console.db import DEFAULT_DB_PATH
from deepgym.console.episode_store import EpisodeStore
from deepgym.console.job_runner import JobRunner
from deepgym.console.job_store import JobStore
from deepgym.console.label_store import LabelStore
from deepgym.console.queue_store import QueueStore
from deepgym.console.run_store import RunStore
from deepgym.console.runner import Runner
from deepgym.console.security import TOKEN_HEADER, TokenedStaticFiles, require_console_access
from deepgym.console.taskset_store import TaskSetStore
from deepgym.console.trace_index import TraceIndex
from deepgym.console.trace_views import TraceFiles
from deepgym.exceptions import DeepGymError
from deepgym.factory.build_store import builds_dir as default_builds_dir
from deepgym.qa.report import report_dir
from deepgym.registry import examples_among
from deepgym.request_errors import ascii_json, validation_error
from deepgym.traces import traces_dir
from deepgym.traces.redacted import redact_error

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / 'static'
MISSING_UI_MESSAGE = (
    'The DeepGym UI is not built, so only the API under /api is served.\n'
    'pip install deepgym already includes the built UI. To build it from a clone of the repo,\n'
    'install bun first (a separate tool that pip does not install), then run:\n'
    '  cd deepgym/console-ui && bun install && bun run build\n'
    'bun install downloads packages from the npm registry, so it needs network access.'
)
API_DESCRIPTION = (
    f'Every call under `/api` needs the launch token in the `{TOKEN_HEADER}` header. '
    'Calls tried from this page send it. From a script, start `deepgym console` with '
    '`DEEPGYM_CONSOLE_TOKEN` set to a secret of your own and send that value. '
    'A POST, PUT or PATCH also needs `Content-Type: application/json`, with or without a body.'
)


def ui_built() -> bool:
    """Return True if the UI's static export is in place."""
    return (STATIC_DIR / 'index.html').is_file()


def create_app(
    db_path: str | Path = DEFAULT_DB_PATH,
    qa_dir: Path | None = None,
    *,
    allow_local_exec: bool = False,
    allowed_hosts: Sequence[str] | None = None,
    token: str | None = None,
    static_dir: Path | None = None,
    builds_dir: Path | None = None,
    datasets_dir: Path | None = None,
    trace_dir: Path | None = None,
) -> FastAPI:
    """Create the console application.

    Args:
        db_path: SQLite file, a ``str`` or ``Path``, for runs, jobs, episodes, task sets,
            labels and review queues.
        qa_dir: Directory of QA report JSON files; defaults to ``deepgym qa``'s.
        allow_local_exec: Allow custom solutions to run on this machine (mode 'local',
            or 'auto' without Daytona). Reference solutions may run locally regardless.
        allowed_hosts: Host headers to accept; None accepts any. Pass the loopback
            names when bound to loopback so other sites can't reach it by DNS rebinding.
        token: Secret every /api call must send as X-DeepGym-Token; it is written into
            the served HTML. Defaults to $DEEPGYM_CONSOLE_TOKEN, else a fresh random one.
        static_dir: Folder of a UI build to serve instead of the bundled one, the same way
            (token in every HTML page, never cached). It must hold an index.html.
        builds_dir: Directory of the records ``deepgym build`` writes, which the ``/builds``
            routes read and a build started from the UI writes to; defaults to
            ``builds_dir()`` in ``deepgym.factory.build_store``. The path is resolved once,
            here: a build started from the UI runs in another folder than the server.
        datasets_dir: Directory /api/datasets builds datasets into and verifies them in;
            defaults to ``~/.deepgym/datasets``. Clients name a folder in it, never a path.
            ``~`` is expanded and the path resolved once, here.
        trace_dir: Directory of ``dg.trace`` files the trace, scan, dataset build and queue
            content routes read; defaults to ``traces_dir()``.

    Returns:
        The FastAPI app. Runs and job episodes left unfinished by a previous process are
        marked failed.

    Raises:
        FileNotFoundError: *static_dir* doesn't exist or has no index.html of its own.
    """
    if static_dir is not None:
        _check_ui_dir(static_dir)
    run_store = RunStore(db_path, unlisted=examples_among)
    run_store.fail_unfinished()
    runner = Runner(run_store, allow_local_exec=allow_local_exec)
    job_store = JobStore(db_path)
    job_store.fail_unfinished()
    job_runner = JobRunner(job_store)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        yield
        runner.shutdown()
        job_runner.shutdown()

    # FastAPI's own reference pages run whatever a CDN serves, unpinned, in this origin, where a
    # script can read the launch token: /docs is replaced by api_reference, which loads the
    # Swagger UI files that ship in this package, and /redoc is off.
    app = FastAPI(
        title='DeepGym UI',
        description=API_DESCRIPTION,
        version=__version__,
        docs_url=None,
        redoc_url=None,
        lifespan=lifespan,
    )
    app.state.runs = run_store
    app.state.episodes = EpisodeStore(db_path)
    app.state.tasksets = TaskSetStore(db_path)
    app.state.labels = LabelStore(db_path)
    app.state.queues = QueueStore(db_path)
    app.state.runner = runner
    app.state.jobs = job_store
    app.state.job_runner = job_runner
    app.state.qa_dir = qa_dir or report_dir()
    app.state.builds_dir = (builds_dir or default_builds_dir()).resolve()
    app.state.trace_dir = trace_dir or traces_dir()
    app.state.traces = TraceIndex(app.state.trace_dir)
    app.state.trace_files = TraceFiles()
    app.state.datasets_dir = (datasets_dir or DEFAULT_DATASETS_DIR).expanduser().resolve()
    app.state.token = token or os.environ.get('DEEPGYM_CONSOLE_TOKEN') or secrets.token_urlsafe(32)
    app.add_exception_handler(RequestValidationError, validation_error)
    app.add_exception_handler(DeepGymError, _deepgym_error)
    if allowed_hosts:
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(allowed_hosts))

    api = APIRouter(prefix='/api', dependencies=[Depends(require_console_access)])
    for module in (
        environments,
        unregistered,
        attempts,
        builds,
        runs,
        jobs,
        episodes,
        traces,
        trace_files,
        trace_qa,
        labels,
        queues,
        scans,
        datasets,
        calibration,
        sandboxes,
        qa,
        glossary,
        tasksets,
    ):
        api.include_router(module.router)
    app.include_router(api)
    app.add_api_route('/docs', api_reference, include_in_schema=False)
    app.mount(SWAGGER_UI_URL, StaticFiles(directory=SWAGGER_UI_DIR), name='swagger-ui')

    if static_dir is not None or ui_built():
        app.mount('/', TokenedStaticFiles(static_dir or STATIC_DIR, app.state.token), name='ui')
    else:
        app.add_api_route('/', _missing_ui, include_in_schema=False)
    return app


def _check_ui_dir(static_dir: Path) -> None:
    """Refuse a folder the server couldn't serve index.html from (it never leaves the folder)."""
    index = static_dir / 'index.html'
    if not static_dir.exists():
        problem = 'does not exist'
    elif not index.is_file():
        problem = 'has no index.html'
    elif not index.resolve().is_relative_to(static_dir.resolve()):
        problem = 'has an index.html that links outside it'
    else:
        return
    raise FileNotFoundError(f'UI folder {static_dir} {problem}')


async def _deepgym_error(request: Request, exc: DeepGymError) -> Response:
    """Answer a request that *exc* ended with its text, redacted, as the ``detail`` a page shows:
    such an error is worded for the user, as a registry.json that does not read. The log gets the
    same line, with the error's class."""
    detail, kind = redact_error(str(exc)), type(exc).__name__
    logger.error('%s %s failed: %s: %s', request.method, request.url.path, kind, detail)
    return Response(ascii_json({'detail': detail}), status_code=500, media_type='application/json')


def _missing_ui() -> PlainTextResponse:
    return PlainTextResponse(MISSING_UI_MESSAGE, status_code=503)
