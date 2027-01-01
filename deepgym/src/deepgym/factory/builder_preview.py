"""Run in-session QA outside the coding agent's sandbox through workspace files."""

import contextlib
import functools
import json
import os
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import BinaryIO
from uuid import UUID, uuid4

from deepgym.error_text import error_text
from deepgym.exceptions import IncompatibleTaskError
from deepgym.factory.approval import content_hashes
from deepgym.factory.builder_gate import (
    copy_file,
    copy_tree,
    gate_build,
    open_directory,
    open_regular_file,
    reject_repository_data,
)
from deepgym.factory.builder_run import run_answer
from deepgym.factory.builder_source import AgentRefusedError
from deepgym.judge import local_runs_root
from deepgym.models import RunResult
from deepgym.qa import QAReport
from deepgym.qa.failed_cases import failed_cases
from deepgym.sandboxes import PROVIDERS
from deepgym.worker_pool import WorkerPool

PREVIEW_DIR = '.deepgym-preview'
"""The folder at the top of a headless build's workspace that carries QA preview requests."""
_ENDED = (
    'The authoring session has ended. To run this command by itself, unset DEEPGYM_BUILD_CHANNEL.'
)
_READ = b'\0'
"""What a command writes over the first letter of the reply once it has read the report in it."""
_RUN = 'run'
"""Stands in a request for the mode of a check, where a ``deepgym run`` asks."""
_ANSWER = 'answer.json'
"""The file beside the request that holds the answer to run, as a JSON string."""


@contextlib.contextmanager
def _copied(workspace: Path, root: int, envs: int, name: str) -> Iterator[Path]:
    """A copy of the gym *name* out of the agent's reach, as long as its folder stays the same."""
    if name in {'', '.', '..'} or Path(name).name != name:
        raise ValueError('Preview needs a direct child of envs/')

    def check_directories(gym: int) -> None:
        for path, parent, fd in ((workspace, None, root), ('envs', root, envs), (name, envs, gym)):
            entry = os.stat(path, dir_fd=parent, follow_symlinks=False)
            if not os.path.samestat(entry, os.fstat(fd)):
                raise ValueError(f'Preview directory was replaced: {path}')

    # Each open is relative to an already opened directory. A concurrent rename cannot
    # redirect the parent to a different tree between validating a path and reading it.
    with (
        open_directory(name, envs) as gym,
        tempfile.TemporaryDirectory(dir=local_runs_root()) as temp,
    ):
        check_directories(gym)
        reject_repository_data(workspace / 'envs' / name)  # A check looks at its copy too.
        dest = Path(temp, 'envs', name)
        copy_tree(gym, dest)
        yield dest
        check_directories(gym)


def _grade(
    workspace: Path,
    root: int,
    envs: int,
    name: str,
    gate: Callable[..., QAReport],
    unread: dict[str, QAReport],
) -> QAReport:
    """Return the report on the gym *name*. *unread* holds that of the last check, by what was
    checked, until somebody has read it. If that is still the same, it is the answer."""
    with _copied(workspace, root, envs, name) as gym:
        note = gym.parent.parent / 'SOURCE.md'
        with contextlib.suppress(FileNotFoundError):
            copy_file(root, note.name, note)
        checked = json.dumps(content_hashes(note.parent))  # Before the gate adds to the copy.
        if checked not in unread:
            unread.clear()
            unread[checked] = gate(gym, source_note=note)
        return unread[checked]


def _serve(
    workspace: Path,
    mode: str,
    gate: Callable[..., QAReport],
    run: Callable[[Path, str], RunResult],
    root: int,
    envs: int,
    channel: int,
    reply: BinaryIO,
    stop: threading.Event,
) -> None:
    previous = ''
    # A coding CLI ends a command after a while, and the check that it asked for goes on. So the
    # report stays here for the next one who asks.
    unread: dict[str, QAReport] = {}
    read: QAReport | None = None  # The last one that somebody has read.
    given = 0  # When the last one was there for who had asked for it.
    while not stop.wait(0.05):
        try:
            if not os.path.samestat(
                os.stat('reply', dir_fd=channel, follow_symlinks=False), os.fstat(reply.fileno())
            ):
                return
            request = os.readlink('request', dir_fd=channel)
        except OSError:
            continue
        if request == previous:
            continue
        previous = request
        # The filesystem bounds the link text. The parent reads it without following it.
        token, _, payload = request.partition('/')
        try:
            if UUID(token).hex != token:
                continue
        except ValueError:
            continue
        requested, _, asked = payload.partition('/')
        name, _, since = asked.partition('/')
        last = next(iter(unread.values()), None)
        if os.pread(reply.fileno(), 1, 0) == _READ:
            read = last
        waited = since.isdecimal() and int(since) < given
        if requested != _RUN and last is read and not waited:
            unread.clear()  # Who waited for another one's report gets the same.
        try:
            if requested == _RUN:
                with _copied(workspace, root, envs, name) as gym:
                    with open_regular_file(_ANSWER, channel) as file:
                        answer = json.load(file)
                    result = run(gym, answer)
                message = {'result': result.model_dump(mode='json', round_trip=True)}
            elif requested == mode:
                report = _grade(workspace, root, envs, name, gate, unread)
                given = time.monotonic_ns()
                message = {
                    'report': report.model_dump(mode='json', round_trip=True),
                    'failed_cases': failed_cases(report),
                }
            else:
                raise ValueError(f'Preview requires the build backend {mode!r}')
        except (ValueError, OSError, IncompatibleTaskError) as exc:
            message = {'error': error_text(exc)}
        except Exception as exc:
            # Provider exceptions can carry request credentials. Keep them in the parent.
            message = {'error': f'Preview QA could not run ({type(exc).__name__})'}
        reply.seek(0)
        reply.write(bytes(len(token)) + json.dumps(message).encode())
        reply.truncate()
        reply.flush()
        os.pwrite(reply.fileno(), token.encode(), 0)  # Publish only a complete response.


def validate_preview_mode(mode: str, unsafe_local_qa: bool) -> None:
    """Require a pinned backend and explicit consent before offering host execution."""
    if mode == 'local':
        if unsafe_local_qa is not True:
            raise AgentRefusedError(
                '--mode local runs agent-authored code on your host. '
                'Use a sandbox backend or pass --unsafe-local-qa for a trusted build.'
            )
    elif mode not in ('daytona', *PROVIDERS):
        raise ValueError(f'QA preview requires an explicit QA backend, got {mode!r}')


@contextlib.contextmanager
def preview_channel(
    workspace: Path,
    mode: str,
    *,
    unsafe_local_qa: bool = False,
    gate: Callable[..., QAReport] | None = None,
    run: Callable[[Path, str], RunResult] | None = None,
) -> Iterator[str]:
    """Serve only the selected backend and the fresh workspace's original envs directory. *gate*
    checks a copy of the gym there, and *run* grades one answer with one. Without them that is
    :func:`~deepgym.factory.builder_gate.gate_build` and
    :func:`~deepgym.factory.builder_run.run_answer`."""
    validate_preview_mode(mode, unsafe_local_qa)
    if os.name != 'posix':
        raise ValueError('QA preview requires POSIX file descriptors and file locks')
    import fcntl

    workspace = workspace.resolve(strict=True)
    channel = workspace / PREVIEW_DIR
    channel.mkdir(mode=0o700)
    with (
        open_directory(workspace) as root,
        open_directory('envs', root) as envs,
        open_directory(channel.name, root) as directory,
        (channel / 'live').open('xb') as live,
        (channel / 'reply').open('x+b') as reply,
    ):
        fcntl.flock(live, fcntl.LOCK_EX)
        stop = threading.Event()
        gate = gate or functools.partial(gate_build, mode=mode)
        run = run or functools.partial(run_answer, mode=mode)

        def serve() -> None:
            try:
                _serve(workspace, mode, gate, run, root, envs, directory, reply, stop)
            finally:
                fcntl.flock(live, fcntl.LOCK_UN)

        try:
            with WorkerPool(1) as pool:
                pool.submit(serve)
                try:
                    yield str(channel)
                finally:
                    stop.set()
        finally:
            reply.truncate(0)
            with contextlib.suppress(FileNotFoundError, IsADirectoryError):
                os.unlink('request', dir_fd=directory)


def request_preview(channel: Path, gym: Path, mode: str) -> tuple[QAReport, str]:
    """Request QA on one workspace gym. Return the report and what
    :func:`~deepgym.qa.failed_cases.failed_cases` lists of it."""
    message = _request(channel, gym, mode)
    return QAReport.model_validate(message['report']), message['failed_cases']


def request_run(channel: Path, gym: Path, answer: str) -> RunResult:
    """Request what *answer* gets from one workspace gym, in the mode of the build."""
    return RunResult.model_validate(_request(channel, gym, _RUN, answer)['result'])


def _request(channel: Path, gym: Path, asked: str, answer: str | None = None) -> dict:
    """Write a request and wait for the reply while the parent owns the live lock."""
    import fcntl

    if '..' in gym.parts or gym.absolute().parent.resolve() != channel.parent / 'envs':
        envs = channel.parent / 'envs'
        raise ValueError(
            f'QA needs a direct child of {envs}, as DEEPGYM_BUILD_CHANNEL is set. If no build is '
            'running, unset it.'
        )
    if not channel.is_dir():
        raise ValueError(_ENDED)
    token = uuid4().hex
    with (channel / 'live').open('rb') as live, (channel / 'reply').open('r+b') as reply:
        waited = ''
        try:
            fcntl.flock(reply, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:  # Another one waits for a check, whose report is for this one too.
            waited = f'/{time.monotonic_ns()}'
            fcntl.flock(reply, fcntl.LOCK_EX)
        if answer is not None:
            (channel / _ANSWER).write_text(json.dumps(answer))
        request = channel / 'request'
        request.unlink(missing_ok=True)
        request.symlink_to(f'{token}/{asked}/{gym.name}{waited}')
        while os.pread(reply.fileno(), len(token), 0) != token.encode():
            try:
                fcntl.flock(live, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                time.sleep(0.05)
            else:
                raise ValueError(_ENDED)
        reply.seek(len(token))
        message = json.load(reply)
        if 'error' in message:
            raise ValueError(message['error'])
        if answer is None:  # A report that nobody has read stays for the next one who asks for it.
            os.pwrite(reply.fileno(), _READ, 0)
    return message
