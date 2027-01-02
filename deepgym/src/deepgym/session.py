"""Live episode sessions: one sandbox, many agent actions, one final score.

A Session keeps a sandbox alive across steps so agents can act on real state
(shell, files, or a desktop), then runs the final verifier against that state.

WARNING: LocalBackend runs agent actions on the host without isolation.
Use a sandbox provider (Daytona or E2B for Linux desktops) for untrusted agents.
"""

from __future__ import annotations

import atexit
import base64
import errno
import functools
import json
import logging
import math
import os
import posixpath
import re
import shlex
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Literal, NamedTuple, Protocol
from uuid import uuid4

from pydantic import JsonValue

from deepgym import full_disk
from deepgym.answer_clock import answer_next
from deepgym.cli_runtime import (
    VERSION_SOURCE,
    CliExecution,
    CliRequest,
    EventObserver,
    execute_cli,
    without_web_search,
)
from deepgym.error_text import error_text, error_trace
from deepgym.exceptions import (
    ActionError,
    AgentReachableError,
    DeepGymError,
    IncompatibleTaskError,
    PolicyProviderError,
    SandboxDiedError,
    SandboxError,
    SandboxExpiredError,
    SandboxUnreachableError,
    SessionClosedError,
    TimeoutError,
    VerifierError,
    infrastructure_failure_kind,
    is_infrastructure_failure,
    provider_proven,
)
from deepgym.file_listing import LISTING_SCRIPT, FileStat, parse_listing
from deepgym.hidden_kept import hidden_into
from deepgym.image_python import ImagePython, _standalone, new_enough
from deepgym.json_reading import read_json, read_json_whole
from deepgym.judge import (
    DEADLINE_GRACE_S,
    NEEDS_ROOT,
    RUNTIME_FILE,
    RUNTIME_SOURCE,
    SANDBOX_ROOT,
    SOLVER_USER,
    ids_are_exclusive,
    local_isolation,
    refuse_on_windows,
    sandbox_python,
)
from deepgym.leftovers import delete_folder
from deepgym.models import (
    NON_ACTING,
    Action,
    MultiTurnEnvironment,
    Observation,
    RunResult,
    Trajectory,
    checked_score,
    is_verdict,
)
from deepgym.process_groups import (
    INTERRUPTED,
    Held,
    kill_group,
    kill_group_of,
    looks_cut_off,
    still_ours,
    was_stopped,
)
from deepgym.process_output import output_of
from deepgym.sandbox import (
    FAILED_AFTER_READING,
    ExecutionResult,
    _extract_json_line,
    _judged_zero,
    build_run_result,
    check_exit,
    ended_twice,
    error_result,
    failure_kind,
    has_verdict,
    own_verdict,
    parse_verifier_output,
    solution_timeout,
    split_wrapped_output,
    wrap_stderr,
)
from deepgym.sandboxes import (
    TRUSTED_PATH,
    ExecResult,
    Sandbox,
    SandboxImage,
    SandboxTimeoutError,
    closed_path,
    open_now,
    sealed_path,
)
from deepgym.sandboxes.desktop import DISPLAY
from deepgym.sandboxes.image_steps import setup_failure
from deepgym.sandboxes.image_variables import (
    REACH,
    for_others,
    image_variables,
    in_parts,
    paths_of,
    usable,
)
from deepgym.sandboxes.setpriv import READ_CAPS, drop_to, must_start
from deepgym.sandboxes.uploads import File, upload_all
from deepgym.tools import HttpTool, lost_response, redact, run_command
from deepgym.verifier_template import guard_crashes
from deepgym.who_waits import agents_code
from deepgym.workdir_unpack import LIMIT_EXIT, SETUP_EXIT

if TYPE_CHECKING:
    from deepgym.sandboxes.daytona import DaytonaDesktop
    from deepgym.sandboxes.e2b.desktop import E2BDesktop

logger = logging.getLogger(__name__)

LOCAL_IMAGE = SandboxImage(None, None, 'the local backend runs on the host, not in an image')

_SANDBOX_WORKDIR = '/tmp/deepgym'
# Unprivileged user that runs sandbox session commands, file writes and the desktop.
_AGENT_USER = 'dgagent'
_AGENT_HOME = f'/home/{_AGENT_USER}'
# Separate unprivileged user for verifiers, so the agent can't read, signal or write to them.
_VERIFIER_USER = 'dgverifier'
_ADD_USER = 'useradd --system --no-create-home --shell /usr/sbin/nologin'
# Root-only directory where file writes are staged before the session user copies them.
_STAGING_DIR = '/opt/deepgym-staging'
# The longest command that goes on a command line, once a provider has quoted it. Linux takes
# 128 KB in one argument, and Modal's client 64 KB in all.
_MAX_COMMAND_LINE = 32 << 10
# Runs the bash command on its stdin as if it were on the command line, with no input of its own.
_COMMAND_ON_STDIN = '_command=$(/bin/cat) || exit; exec < /dev/null; eval "$_command"'
# What the agent is told of its work directory, in front of what its next command prints.
_MADE_AGAIN = '[The working directory %s was no longer there. An empty one is in its place now.]\\n'
_OPENED_AGAIN = '[The working directory %s was closed. It is open again now.]\\n'
_NO_FOLDER = 'the working directory is gone, and no empty one can be put in its place'
# The exit code of a command that was killed.
_KILLED = 137
# The most characters that a step gives of what a stopped command had printed: half from its start,
# half from its end. A loop without an end prints millions in a second, and no model takes so much:
# its run would end there, though it could mend the loop.
_MOST_OF_A_STOPPED = 100_000
# Verifier scripts: readable by the verifier user only.
_VERIFIER_DIR = '/opt/deepgym-verifier'
# What deepgym_solution notes of the code that it has at work, and the crash guard of what a
# verifier is told: the verifier user's alone. Nothing is loaded from here.
_NOTES_DIR = f'{_VERIFIER_DIR}/notes'
# deepgym_solution for verifiers, readable by the solver user it starts code as.
_RUNTIME_DIR = '/opt/deepgym-runtime'
# The loopback-only network namespace, bind-mounted so it outlives any process.
_NETNS = '/opt/deepgym-netns'
# Folders root trusts and DeepGym's own. The agent owns its work directory, so one that
# holds or sits in any of these would let it plant files that root later runs or reads.
_PROTECTED_PATHS = tuple(
    PurePosixPath(path)
    for path in (
        '/bin', '/boot', '/dev', '/etc', '/lib', '/lib32', '/lib64', '/libx32', '/proc',
        '/root', '/run', '/sbin', '/sys', '/usr', '/var',
        SANDBOX_ROOT, _STAGING_DIR, _VERIFIER_DIR, _RUNTIME_DIR, _NETNS,
    )
)  # fmt: skip
OUTPUT_DIR = '/logs/artifacts'
"""Harbor's folder for what an agent hands in: the one place in ``/logs`` that is the agent's."""
# Seconds to take over, pack or unpack a work directory, or to list it with the agent's
# home (they may be large).
_TRANSFER_TIMEOUT_S = 600
# Largest gzipped work directory archive_workdir hands back; it is held in memory.
_MAX_ARCHIVE_BYTES = 256 << 20
# Image variables that a CLI, a desktop and a verifier get, besides PATH: locale and terminal only.
# Every command here clears the whole image environment at the provider, so no loader or
# startup variable (LD_*, BASH_ENV, GCONV_PATH, PERL5OPT, ...) can point a root process at
# a file the agent wrote. A command of the agent's gets all of them, but only once it is no
# longer root's, and that it can use (see SandboxBackend.command_env).
_AGENT_KEEP = ('LANG', 'LC_ALL', 'LC_CTYPE', 'TERM', 'TZ')
_STEP_OUTPUT = '_step_output.txt'
# Names, for a final verifier, the file with the agent's final reply (see Session.reply):
# always there, empty when the agent gave none, and never in the agent's work directory.
_FINAL_REPLY_ENV = 'DEEPGYM_FINAL_REPLY'
_FINAL_REPLY_FILE = 'final_reply.txt'
# errno names for a write the agent's own files block (a folder where the file goes, a file
# where a folder goes, a link or mode it set, a name too long, a FIFO with no reader), raised
# before any byte is written. Any other write failure is the sandbox's. Names, as the
# numbers vary by platform.
_BLOCKED_ERRNOS = (
    'EACCES', 'EEXIST', 'EISDIR', 'ELOOP', 'ENAMETOOLONG', 'ENOTDIR', 'ENXIO', 'EPERM',
)  # fmt: skip
# Linux opens no path of this many bytes (its PATH_MAX, which counts the null byte at the end). A
# much longer one can't even be sent there: it doesn't fit on a command line.
_PATH_MAX = 4096
# Opens a write target without blocking on a FIFO the agent left there (ENXIO instead). Windows
# has no such flag, and has to get as far as the message that says to use WSL.
_WRITE_FLAGS = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, 'O_NONBLOCK', 0)
# Run as the session user to write stdin to argv[1]: exits 3 if the agent's files block it,
# including a link it planted at the path, whatever the error following that link.
_WRITE_AS_AGENT = f"""
import errno, os, sys
try:
    os.makedirs(os.path.dirname(sys.argv[1]), exist_ok=True)
    fd = os.open(sys.argv[1], os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NONBLOCK, 0o666)
except OSError as exc:
    print(exc, file=sys.stderr)
    blocked = exc.errno in {{getattr(errno, n) for n in {_BLOCKED_ERRNOS}}}
    sys.exit(3 if blocked or os.path.islink(sys.argv[1]) else 1)
with os.fdopen(fd, 'wb') as out:
    out.write(sys.stdin.buffer.read())
"""

# The same for several files: a line of JSON on stdin says how long each path's content is, and the
# contents follow. What is in the way ends it, and the script above can then say what that is.
# `make` and its like ask which file is newer, so each gets a later time than the one before, up to
# now: a millisecond later if that much time has gone by since the file on stdin came.
_WRITE_ALL_AS_AGENT = """
import contextlib, json, os, sys, time
places, now = json.loads(sys.stdin.buffer.readline()), time.time_ns()
step = min(10**6, max(1, (now - os.fstat(0).st_mtime_ns) // len(places)))
for n, (path, size) in enumerate(places, 1 - len(places)):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NONBLOCK, 0o666)
    with os.fdopen(fd, 'wb') as out:
        out.write(sys.stdin.buffer.read(size))
    with contextlib.suppress(OSError):  # not the agent's own file
        os.utime(path, ns=(now + n * step,) * 2)
"""


class VerifierUploadError(SandboxError):
    """Raise when the provider fails to take a session verifier's code, or its copy of the
    agent's final reply, or the sandbox has no folder or too little room left to start the
    verifier.

    It goes to the verifier's own folder, but on the disk the agent shares, so once the
    agent has acted it may be why (it filled the disk or its inodes): as for any write
    after an action, that is its judged 0 unless the network or provider failed (see
    :func:`failure_result`). A provider error on a disk that root measures as full is no
    provider failure. Before any action, it is ours: no verdict.

    Args:
        message: What failed.
        truncated: Whether what failed is a bound DeepGym sets on the agent's output (a
            Windows capture's size, or what its archive unpacks to): the episode's judged 0
            is then marked ``truncated``.
    """

    def __init__(self, message: str, *, truncated: bool = False) -> None:
        super().__init__(message)
        self.truncated = truncated


class GraderSetupError(SandboxError):
    """Raise when a grader can't restore a submission for a reason of its own: it couldn't
    start or set itself up, or prepare the empty work directory, all before the submission
    is touched; its image lacks a command the restore runs; or its python3's tarfile doesn't
    apply the limited unpack's header checks. No verdict, whatever the submission was (see
    :func:`failure_result`)."""


class GraderSetupTimeoutError(GraderSetupError, TimeoutError):
    """Raise when a grader's own setup runs out of time: a :class:`GraderSetupError` that
    still reads as a timeout (``timeout``)."""


@contextmanager
def graders_own(failed: str) -> Iterator[None]:
    """Raise what fails inside, before any submission is involved, as the grader's own
    failure: a :class:`GraderSetupError` that says *failed* and why, chained to what failed
    (a :class:`GraderSetupTimeoutError` for a timeout)."""
    try:
        yield
    except TimeoutError as exc:
        raise GraderSetupTimeoutError(f'{failed}: {exc}') from exc
    except Exception as exc:
        raise GraderSetupError(f'{failed}: {exc}') from exc


class StepResult(NamedTuple):
    """Outcome of one agent action."""

    observation: Observation
    reward: float
    done: bool


class VerifierOutput(NamedTuple):
    """What a session verifier printed, with stdout and stderr kept apart."""

    exit_code: int
    stdout: str
    stderr: str


class SessionBackend(Protocol):
    """Where a session's actions actually run."""

    sandbox_id: str
    sandbox_lifetime_s: int | None
    """The sandbox's ``lifetime_s`` (see :class:`~deepgym.sandboxes.Sandbox`). A session reads
    a backend class that leaves the attribute out as None."""
    desktop_deadlines: bool
    """Whether :meth:`act` and :meth:`screenshot` take a ``timeout``. A session reads a backend
    class that leaves the attribute out as False."""
    python: str

    def exec(self, command: str, timeout: int, env: dict[str, str] | None = None) -> ExecResult:
        """Run a bash command in the work directory."""
        ...

    def exec_input(self, command: str, data: str, timeout: float) -> ExecResult:
        """Run a bash command as exec does, with *data* on its stdin; where the backend
        isolates the agent, *data* is never in a file the session user can read."""
        ...

    def write_file(self, path: str, content: bytes) -> None:
        """Write a file relative to the work directory.

        ActionError means the agent's own files are in the way, not that the sandbox failed.
        A backend class can also have a ``write_together``, as :class:`SandboxBackend` does.
        """
        ...

    def verify(self, code: str, timeout: int, env: dict[str, str] | None = None) -> VerifierOutput:
        """Run verifier *code* in the work directory, out of the agent's reach where possible.

        Where the backend can isolate code from the verifier, it sets ``DEEPGYM_RUNTIME``
        and the other variables ``deepgym_solution`` needs, with *timeout* as the deadline
        for the code it loads; the verifier gets ``DEADLINE_GRACE_S`` more to report. Its
        stdout and stderr come back apart, so only stdout can carry a verdict.
        """
        ...

    def write_reply(self, content: bytes) -> str:
        """Write the agent's final reply where a verifier can read it and the agent can't
        write, and return the file's path."""
        ...

    def disk_short(self) -> str | None:
        """What the agent's own disk has left for a verifier, if that is too little to start a
        program; an empty text if it has room. None if nobody can say, or if others share the disk,
        as for a backend class without the method."""
        ...

    def stop_agent_processes(self) -> None:
        """Kill every process the agent left running, before a final verifier that grades
        only its files (see ``MultiTurnEnvironment.stop_agent_before_grading``).

        Raises:
            SandboxError: If one may still be running.
        """
        ...

    def start_desktop(self) -> None:
        """Start the desktop so GUI actions and screenshots work."""
        ...

    def act(self, action: Action) -> None:
        """Apply a GUI action."""
        ...

    def screenshot(self) -> str:
        """Return the screen as a base64 PNG."""
        ...

    def booted_image(self) -> SandboxImage:
        """Return the image the sandbox booted and its digest (see :class:`Sandbox`)."""
        ...

    def list_files(self) -> dict[str, FileStat]:
        """List the regular files under the work directory and the agent's home, by absolute
        path (see :data:`~deepgym.file_listing.LISTING_SCRIPT`). A backend class of the
        caller's own may leave it out; a session then lists no files.

        Raises:
            DeepGymError: If the backend lists no files, as the local backend does.
            SandboxError: If the listing fails or comes back cut.
        """
        ...

    def close(self) -> None:
        """Release the sandbox."""
        ...


@functools.cache
def _warn_unisolated_actions() -> None:
    """Say once per process that local sessions run agent actions on the host unsandboxed
    (their results record it as ``isolation='none'``)."""
    logger.warning(
        'A local session runs agent actions on this machine with no sandbox; use a sandbox '
        'provider for any agent you do not trust'
    )


class LocalBackend:
    """Run actions in a host temp directory. Dev/testing only: no isolation, no desktop."""

    sandbox_id = 'local-session'
    sandbox_lifetime_s = None
    desktop_deadlines = False
    python = shlex.quote(sys.executable)

    def __init__(self) -> None:
        refuse_on_windows()
        _warn_unisolated_actions()
        # By their real paths, wherever TMPDIR leads: the verifier finds itself in the real one,
        # and the local sandbox on Linux has a folder only at the path that it is given.
        self._dir = Path(tempfile.mkdtemp(prefix='deepgym_session_')).resolve()
        self._remakes_folder = True  # see note_folder
        self._commands: set[subprocess.Popen] = set()  # each with a process that may still run
        # deepgym_solution for verifiers, outside the work directory the agent writes to.
        runtime = Path(tempfile.mkdtemp(prefix='deepgym_runtime_')).resolve()
        # What a verifier is told: empty until the first one writes it, but there from the start.
        (runtime / '.told').touch()
        self._runtime = runtime / RUNTIME_FILE
        self._runtime.write_text(RUNTIME_SOURCE, encoding='utf-8')
        _open_here.add(self)

    def exec(self, command: str, timeout: int, env: dict[str, str] | None = None) -> ExecResult:
        """Run *command* with bash in the temp directory; output is stdout, then stderr. If it can't
        start there, it fails with exit code 126.

        Raises:
            TimeoutError: If the command exceeds *timeout* seconds.
        """
        try:
            if note := self._ready_dir():
                command = f'{_tells(note, self._dir)}\n{command}'
            if _fits_command_line(command):
                return _joined(self._run(command, timeout, env))
            return _joined(self._run(_COMMAND_ON_STDIN, timeout, env, command))
        except VerifierUploadError as exc:
            return ExecResult(126, f'Not run: {exc}')

    def exec_input(self, command: str, data: str, timeout: float) -> ExecResult:
        """Run *command* as :meth:`exec` does, with *data* on its stdin.

        Raises:
            TimeoutError: If the command exceeds *timeout* seconds.
        """
        return _joined(self._run(command, timeout, None, data))

    def _ready_dir(self) -> str:
        """See to it that a process can start in the temp directory, whatever the agent left there,
        and return the note for the agent on that. What is in a closed folder still counts.

        Raises:
            VerifierUploadError: If that can't be.
        """
        folder = self._dir
        if not self._remakes_folder:
            return ''
        with _entering(folder):
            if folder.is_dir() and os.access(folder, os.X_OK):
                return ''
            if folder.is_dir() and not folder.is_symlink():
                folder.chmod(0o700)
                return _OPENED_AGAIN
            folder.unlink(missing_ok=True)
            folder.mkdir(0o700)
        return _MADE_AGAIN

    def note_folder(self) -> None:
        """Note what the setup left, as :meth:`SandboxBackend.note_folder` does."""
        self._remakes_folder = os.path.exists(f'{self._dir}/.')  # one that can be entered

    def _run(
        self,
        command: str,
        timeout: float,
        env: dict[str, str] | None,
        data: str | None = None,
        fds: tuple[int, ...] = (),
    ) -> VerifierOutput:
        """Run *command* with bash in the temp directory and with the open files *fds*, keeping
        stdout and stderr apart.

        Raises:
            SandboxTimeoutError: If the command exceeds *timeout* seconds, with what it printed.
            SandboxUnreachableError: If a stop of everything came meanwhile, and it failed or is a
                verifier.
            VerifierUploadError: If the temp directory can't be entered.
        """
        proc_env = {'PATH': '/usr/bin:/bin:/usr/sbin:/sbin:/usr/local/bin', **(env or {})}
        self._forget_ended()  # What was stopped just before, say: this one may run for long.
        entering = _entering(self._dir) if self._remakes_folder else nullcontext()
        # Own process group, so background children die with the command, the session or
        # this process.
        with entering, Held(['bash', '-c', command]) as held:
            proc = subprocess.Popen(
                held.argv,
                stdin=subprocess.DEVNULL if data is None else subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                errors='replace',
                cwd=self._dir,
                env=proc_env,
                start_new_session=True,
                pass_fds=(*held.pass_fds, *fds),
            )
            self._commands.add(proc)
            held.release(proc.pid)
            try:
                if fds:  # a verifier: its verdict counts once it has ended, whatever it left
                    stdout, stderr = output_of(proc, timeout, has_verdict, lives_on=True)
                else:
                    stdout, stderr = proc.communicate(data, timeout=timeout)
            except subprocess.TimeoutExpired as exc:
                kill_group_of(proc)
                printed = VerifierOutput(proc.returncode, *output_of(proc, math.inf))
                raise SandboxTimeoutError(
                    f'Command exceeded {timeout}s timeout', _joined(printed).output
                ) from exc
            finally:
                self._forget_ended()
        code = proc.returncode
        # A verifier can catch the signal, give a 0 and end well.
        if (code or fds) and was_stopped(held.watcher, wait=looks_cut_off(code, stderr)):
            raise SandboxUnreachableError(INTERRUPTED)
        return VerifierOutput(code, stdout, stderr)

    def _forget_ended(self) -> None:
        """Drop each command with no process left, since the system can give its number to another
        program, which :meth:`close` would then kill."""
        for command in list(self._commands):  # A copy: commands can run at once, in threads.
            if not still_ours(command):
                self._commands.discard(command)

    def write_file(self, path: str, content: bytes) -> None:
        """Write *content* to *path* inside the temp directory.

        Raises:
            ActionError: If the agent's own files are in the way (see ``_BLOCKED_ERRNOS``).
            SandboxError: If the write fails any other way.
        """
        target = self._dir / path
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(target, _WRITE_FLAGS, 0o666)
        except OSError as exc:
            if errno.errorcode.get(exc.errno) in _BLOCKED_ERRNOS or target.is_symlink():
                raise ActionError(f'Failed to write {path}: {exc}') from exc
            raise SandboxError(f'Failed to write {path}: {exc}') from exc
        try:
            with os.fdopen(fd, 'wb') as file:
                file.write(content)
        except OSError as exc:
            raise SandboxError(f'Failed to write {path}: {exc}') from exc

    def verify(self, code: str, timeout: int, env: dict[str, str] | None = None) -> VerifierOutput:
        """Run verifier *code*; it shares the agent's user here.

        Code it loads through ``deepgym_solution`` runs in the local judge's sandbox, which
        reads the runtime and the agent's working directory: the files the agent wrote.
        """
        self._ready_dir()
        isolation = local_isolation([str(self._runtime.parent), str(self._dir)])
        runtime = {
            'DEEPGYM_ISOLATION': json.dumps(isolation),
            'DEEPGYM_RUNTIME': str(self._runtime),
            'DEEPGYM_PYTHON': sandbox_python(),
            'DEEPGYM_NOTES': str(self._runtime.parent),
            'DEEPGYM_LIMIT': str(timeout),
            'DEEPGYM_POLICY_DIR': str(self._dir),
        }
        # That code runs in here. The verifier's own temporary folder stays the agent's, since it
        # may look there for a file of the agent's.
        scratch = tempfile.mkdtemp(prefix='deepgym_scratch_')
        runtime['DEEPGYM_SCRATCH'] = os.path.realpath(scratch)
        env = {**runtime, **(env or {})}
        try:
            with _nameless_file(code.encode('utf-8')) as script:
                loader = f"exec(compile(open({script}, 'rb').read(), '<verifier>', 'exec'))"
                # There are verifiers that use base64 and leave its import to this line.
                command = f'{self.python} -I -c "import base64;{loader}"'
                return self._run(command, timeout + DEADLINE_GRACE_S, env, fds=(script,))
        finally:
            delete_folder(scratch)

    def write_reply(self, content: bytes) -> str:
        """Write *content* beside the runtime, outside the work directory; return its path."""
        path = self._runtime.with_name(_FINAL_REPLY_FILE)
        path.write_bytes(content)
        return str(path)

    def start_desktop(self) -> None:
        """Refuse: the local backend has no display."""
        raise IncompatibleTaskError('Desktop environments need Daytona or E2B')

    def act(self, action: Action) -> None:
        """Refuse: the local backend has no display."""
        raise IncompatibleTaskError('GUI actions need Daytona or E2B')

    def list_files(self) -> dict[str, FileStat]:
        """Refuse: only a sandbox lists files; the local backend runs no desktop episode."""
        raise DeepGymError('This backend does not list files')

    def screenshot(self) -> str:
        """Refuse: the local backend has no display."""
        raise IncompatibleTaskError('Screenshots need Daytona or E2B')

    def booted_image(self) -> SandboxImage:
        """Return :data:`LOCAL_IMAGE`: there is no image."""
        return LOCAL_IMAGE

    def stop_agent_processes(self) -> None:
        """Kill the process group of every command that still runs or has left something
        running, such as the agent's background processes. One that left its group (setsid)
        survives: nothing is isolated here."""
        self._forget_ended()
        for command in list(self._commands):
            kill_group(command.pid)

    def close(self) -> None:
        """Kill leftover background processes and delete the temp directory."""
        self.stop_agent_processes()
        delete_folder(self._dir)
        delete_folder(self._runtime.parent)
        _open_here.discard(self)


_open_here: set[LocalBackend] = set()
if hasattr(os, 'register_at_fork'):  # Those of its parent are not a child's to close.
    os.register_at_fork(after_in_child=_open_here.clear)


@atexit.register
def _close_open_here() -> None:
    """Python can end with a session open: Ctrl-C doesn't wait for a model that is thinking, and
    Python not for a daemon thread, which must not get a score then."""
    if _open_here:
        open_now.python_ends()
    for backend in tuple(_open_here):
        backend.close()


# Runs as root inside a fresh network namespace: bring loopback up (it starts down and
# slim images have no `ip`), then sleep forever to keep the namespace alive.
_LOOPBACK_UP_THEN_SLEEP = """
import fcntl, os, socket, struct
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
flags = struct.unpack('16sH', fcntl.ioctl(s, 0x8913, struct.pack('16sH', b'lo', 0)))[1]
fcntl.ioctl(s, 0x8914, struct.pack('16sH', b'lo', flags | 1))
os.execvp('sleep', ['sleep', 'infinity'])
"""


# Lets the verifier user start the code it loads (deepgym_solution), and nothing else, as the
# solver with every privilege dropped: sudo runs setpriv as root, which clears the solver's
# supplementary groups (sudo would otherwise restore an image group membership) and sets
# no-new-privs and an empty bounding set before exec. The rule pins every setpriv argument
# but the command, so it can only drop to the solver. A printf format: the %s are setpriv's
# path, the solver's uid and gid, and twice the capabilities, with a backslash before each comma,
# which would otherwise end the command.
_SUDOERS_RULE = (
    f'{_VERIFIER_USER} ALL=(root) NOPASSWD: {" ".join(drop_to("%s", "%s", "%s", "%s"))} *\\n'
)

# Dropping to a session user must grant that fresh account's rights and nobody else's.
_IDS_ARE_EXCLUSIVE = ids_are_exclusive(_AGENT_USER, _VERIFIER_USER, SOLVER_USER)

# Make a root-owned directory the agent can neither redirect nor rewrite. Refuses a symlink
# or a path that resolves elsewhere (a link anywhere above it), creates it, then forces root
# ownership and the mode, which ``mkdir -p -m`` leaves untouched on a directory that already
# exists. Defined once and called for every harness directory.
_HARDEN_DIR = (
    'harden() { '
    'if [ -L "$1" ]; then echo "$1 is a symlink"; exit 1; fi; '
    'mkdir -p "$1"; '
    'if [ "$(realpath "$1")" != "$1" ]; then echo "$1 resolves elsewhere"; exit 1; fi; '
    'chown 0:0 "$1"; chmod "$2" "$1"; }'
)

# The two lines that a session's setup ends with: its users, its tools and what takes away the
# kernel's capabilities, and where the work directory really is. An image may greet in front of
# them. A sandbox may return stderr behind them, where useradd warns of an image without
# /usr/sbin/nologin, such as Alpine's.
_SETUP_SAID = re.compile(r'^((?:\d+ ){4}[01](?: \S+){6})\n(/.*)$', re.MULTILINE)

# The line of a restore that names the places which are free in the clean image, as JSON. It is
# read out of all that was printed, for the same reasons.
_FREE = 'deepgym-free-places '
_FREE_SAID = re.compile(rf'^{_FREE}(\[.*\])$', re.MULTILINE)

# Enters the folder $1, or says which of the folders above it, $2 and on, is closed to this user.
# DeepGym never opens one itself: its mode is the will of the image's author. If only $1 is closed,
# that is no obstacle: it is the agent's own, who can open it.
_ENTERS = (
    'cd "$1" && exit; shift; for folder; do [ -x "$folder" ] || { echo "$folder is closed to it. '
    'Open it in the image: RUN chmod o+x $folder"; exit 1; }; done'
)

# Some small images lack tar or gzip, and no agent may get a 0 for that, so setup packs the staging
# directory, which is empty then.
_CAN_PACK = (
    f'why=$(tar -C {_STAGING_DIR} -czf /dev/null . 2>&1) || '
    '{ echo "the image cannot pack files, as a Harbor task needs it to. '
    'Install tar and gzip in it: $why"; exit 1; }\n'
)

# Run in the sandbox at setup to prove only root can change what TRUSTED_PATH finds.
_SEALED_PATH_CHECK = Path(sealed_path.__file__).read_text(encoding='utf-8')
_CLOSED_PATH_LOOK = Path(closed_path.__file__).read_text(encoding='utf-8')
# What the first prints if all is well, and behind it what the second found, if anything.
_CHECKED_PATH = re.compile(rf'{sealed_path.SEALED}(?:\s+(\{{.*\}}))?')


_ArtifactPaths = Sequence[tuple[str, Sequence[str]]]


_STOP_WAIT_S = 600
"""Seconds :meth:`SandboxBackend.stop_agent_processes` waits for the agent's killed
processes to be gone: the kernel ends one within milliseconds of the kill, but one that
waits for a slow disk, such as a database, not before the disk is done."""

AGENT_TASKS = 512
"""Processes and threads the agent's user may run at once in an environment that stops the
agent before grading (:attr:`~deepgym.models.MultiTurnEnvironment.stop_agent_before_grading`),
set on each of its shell commands in a sandbox (``ulimit -u``). E2B's default sandbox
(2 vCPUs, 473 MiB) allows 3,741 tasks in all (``kernel.threads-max``); a fork bomb there
was held at 512 with 306 MiB available, so E2B's own agent could still start the stop and
the verifier. A coding agent's commands run a few dozen. A sandbox whose own hard limit is
lower is refused when the session starts (see :meth:`SandboxBackend.check_task_limit`).

Measured on E2B only. The local backend sets no limit. A Docker sandbox allows 512
processes in all (``--pids-limit``), so a fork bomb still takes every task there (the
episode is still a judged 0). gVisor, which Modal runs, shows no check of this limit when
a process is created: read in its source, not run."""

# Print the hard limit on processes that the sandbox's commands start with, and so the
# agent's (setpriv keeps it): ``task-limit N``, ``unlimited`` or ``-`` where it can't be read.
_READ_TASK_LIMIT = (
    'tasks=-\n'
    'if [ -r /proc/self/limits ]; then\n'
    '  while read -r name kind soft hard rest; do\n'
    '    case "$name $kind" in "Max processes") tasks=$hard;; esac\n'
    '  done < /proc/self/limits\n'
    'fi\n'
    'echo "task-limit $tasks"'
)


def _task_limit(lines: Sequence[str]) -> int | None:
    """The hard limit on processes that setup's ``task-limit`` line in *lines* reports;
    None for no limit, or none reported."""
    for line in reversed(lines):
        if line.startswith('task-limit '):
            value = line.removeprefix('task-limit ').strip()
            return int(value) if value.isdecimal() else None
    return None


def _artifact_command(operation: str, artifacts: _ArtifactPaths, *apart: str) -> str:
    """Invoke the framework's artifact reader with a trusted interpreter inside the sandbox."""
    return _standalone('harbor/artifacts.py', operation, json.dumps(artifacts), *apart)


def _take_over(quoted: str) -> str:
    """Give the grader ownership of a verified work directory without following links."""
    return f'chown -hR 0:0 {quoted} && chmod -R a-st {quoted}'


class SandboxBackend:
    """Run actions in a throwaway sandbox from any provider (see :mod:`deepgym.sandboxes`).

    A Harbor task with vm_user uses the image account and the VM's process context.
    This mode trusts the agent, which can be root. In isolated sessions, agent commands,
    file writes and the desktop run as one unprivileged user and verifiers as another,
    both with every capability dropped. Separate users keep the agent from reading,
    signalling or writing into a verifier.
    The agent also gets no-new-privs and an empty bounding set, so no setuid binary
    lifts it. Where sudo exists, the verifier keeps it, limited to starting the code it
    loads through ``deepgym_solution`` as a third user that can't touch the verifier,
    with no-new-privs like the agent;
    elsewhere the verifier is locked down like the agent and ``deepgym_solution`` is
    unavailable. When the provider doesn't block the network itself, everything joins
    one loopback-only network namespace, so servers started during setup stay reachable
    across steps while the internet and the host are not.

    With *packs*, setup also requires tar and gzip, with which Harbor's files are handed over.
    With *by_path*, files are taken from the work directory, or put into it, by its path.
    What the run *needs* of the image's python3 is tried there too.

    The agent owns the work directory, *workdir* (``/tmp/deepgym`` unless given), and
    everything already in it. Every command root runs here resolves binaries through
    :data:`~deepgym.sandboxes.TRUSTED_PATH` with an empty environment (:func:`trusted`), or
    by absolute path, never through the image's PATH, which may include that directory.
    """

    python = 'python3'
    desktop_deadlines = True
    own_disk = False  # see Sandbox.own_disk
    # The hard limit on processes that setup read (see _READ_TASK_LIMIT); None for none.
    _task_limit: int | None = None
    # Where Harbor's folder for outputs really is: an image may have a link at OUTPUT_DIR.
    output_dir = OUTPUT_DIR
    remark = ''
    """What the setup found of the image and the result of a run has to say, in ``stderr``."""

    def __init__(
        self,
        sandbox: Sandbox,
        workdir: str = _SANDBOX_WORKDIR,
        *,
        desktop: DaytonaDesktop | E2BDesktop | None = None,
        allow_tmp: bool = False,
        own_workdir: bool = True,
        isolate_processes: bool = False,
        public_network: bool = False,
        vm_user: str | None = None,
        reserved: Sequence[str] = (),
        packs: bool = False,
        by_path: bool = False,
        needs: ImagePython = ImagePython(),
    ) -> None:
        self._sandbox = sandbox
        self.from_snapshot = False
        self.agent_stopped = False
        self.cli_internet = False
        self.cli_web_search = False
        self.agent_tasks: int | None = None
        self._remakes_folder = True  # see note_folder
        self.vm_context = vm_user is not None
        self._reserved = reserved
        self._desktop = desktop
        self.sandbox_id = sandbox.id
        # A sandbox class of the caller's own may be older than the protocol's `lifetime_s`.
        self.sandbox_lifetime_s: int | None = getattr(sandbox, 'lifetime_s', None)
        self.own_disk = getattr(sandbox, 'own_disk', False)
        self._clear: dict[str, str] = {}
        try:
            try:
                self._workdir = check_workdir(workdir, reserved, allow_tmp=allow_tmp)
            except ValueError as exc:
                raise SandboxError(str(exc)) from exc
            quoted = shlex.quote(self._workdir)
            users = sandbox.exec(
                trusted(
                    'set -eu\n'
                    f'{new_enough(needs.oldest)}\n'
                    f'[ "$(id -u)" = 0 ] || {{\n{NEEDS_ROOT}}}\n'
                    "command -v setpriv >/dev/null || { echo 'the image has no setpriv. Install "
                    "util-linux in it, or on Ubuntu 18.04 the package setpriv'; exit 1; }\n"
                    f'{READ_CAPS}'
                    f'{_HARDEN_DIR}\n'
                    'harden /opt 755\n'
                    f'useradd --system --create-home --home-dir {_AGENT_HOME} '
                    # Git uses the Unix full name when the image sets no commit identity.
                    f'--comment {_AGENT_USER} --shell /usr/sbin/nologin {_AGENT_USER}\n'
                    f'chmod 755 {_AGENT_HOME}\n'
                    f'{_ADD_USER} {_VERIFIER_USER}\n'
                    f'harden {_STAGING_DIR} 700\n'
                    f'{_CAN_PACK if packs else ""}'
                    f'harden {_VERIFIER_DIR} 750\n'
                    f'chgrp {_VERIFIER_USER} {_VERIFIER_DIR}\n'
                    'solver=0; solver_uid=-; solver_gid=-\n'
                    'if command -v sudo >/dev/null && [ -d /etc/sudoers.d ]; then\n'
                    f'  {_ADD_USER} {SOLVER_USER}\n'
                    f'  solver_uid=$(id -u {SOLVER_USER}); solver_gid=$(id -g {SOLVER_USER})\n'
                    # sudo skips names with a dot, so the rule counts only once visudo has
                    # passed it and a rename puts it in place whole, never through a link.
                    '  rule=$(mktemp /etc/sudoers.d/.deepgym.XXXXXX)\n'
                    "  caps=$(IFS=,; printf '%s\\\\,' $no_caps); caps=${caps%??}\n"
                    f'  printf {shlex.quote(_SUDOERS_RULE)} "$(command -v setpriv)" '
                    '"$solver_uid" "$solver_gid" "$caps" "$caps" > "$rule"\n'
                    '  chmod 440 "$rule"; visudo -cqf "$rule"\n'
                    '  mv -f "$rule" /etc/sudoers.d/deepgym\n'
                    f'  harden {_RUNTIME_DIR} 755\n'
                    f'  harden {_NOTES_DIR} 700; chown {_VERIFIER_USER} {_NOTES_DIR}\n'
                    # As in a local session: what a verifier is told, there from the start and
                    # found beside deepgym_solution, in a folder that only root can write.
                    f'  : > {_NOTES_DIR}/.told; chown {_VERIFIER_USER} {_NOTES_DIR}/.told\n'
                    f'  ln -sfn {_NOTES_DIR}/.told {_RUNTIME_DIR}/.told\n'
                    '  solver=1\n'
                    'fi\n'
                    f'mkdir -p {quoted}\n'
                    f'{_IDS_ARE_EXCLUSIVE}\n'
                    f'{_READ_TASK_LIMIT}\n'
                    f'echo "$(id -u {_AGENT_USER}) $(id -g {_AGENT_USER}) '
                    f'$(id -u {_VERIFIER_USER}) $(id -g {_VERIFIER_USER}) '
                    '$solver $solver_uid $solver_gid '
                    '$(command -v setpriv) $(command -v nsenter || echo -) '
                    '$(command -v sudo || echo -) $no_caps"\n'
                    f'realpath {quoted}\n'
                ),
                timeout=_TRANSFER_TIMEOUT_S,
            )
            _check_alive(users.exit_code, self.exec_trusted)
            if users.exit_code != 0:
                raise SandboxError(f'Could not prepare the sandbox: {setup_failure(users.output)}')
            if not (found := [*_SETUP_SAID.finditer(users.output)]):
                raise SandboxError(f'The session setup gave no users: {users.output}')
            ids, real = found[-1].groups()
            self._task_limit = _task_limit(users.output[: found[-1].start()].splitlines())
            (agent_uid, agent_gid, verifier_uid, verifier_gid, solver, solver_uid, solver_gid,
             setpriv, nsenter, sudo, no_caps) = ids.split()  # fmt: skip
            # Setup proved them exclusive; this guards the parse before they reach setpriv.
            user_ids = [agent_uid, agent_gid, verifier_uid, verifier_gid]
            if solver == '1':
                user_ids += [solver_uid, solver_gid]
            if not all(v.isdecimal() and int(v) > 0 for v in user_ids):
                raise SandboxError(f'Refusing session users with root or unknown ids: {ids!r}')
            # The folder may be a link in the image: own and use where it really leads.
            try:
                self._workdir = check_workdir(real.strip(), reserved, allow_tmp=allow_tmp)
            except ValueError as exc:
                raise SandboxError(f'{workdir!r} leads to {real.strip()!r}: {exc}') from exc
            # Every image variable, cleared at the provider so the first binary of each
            # root command (sh, setpriv, ...) never loads what the image's env names, and no
            # bash warns, after an answer read below, of a locale that the image lacks.
            self._image = _image_env(sandbox)
            self._clear = sandbox.cleared = dict.fromkeys(self._image, '')
            home, owner = _AGENT_HOME, _AGENT_USER + ':'
            if vm_user is not None:
                agent_uid, agent_gid, home = _vm_account(sandbox, vm_user)
                owner = f'{agent_uid}:{agent_gid}'
            if own_workdir and self._workdir != '/tmp':
                owned = sandbox.exec(
                    trusted(f'chown -R {owner} {shlex.quote(self._workdir)}'),
                    timeout=_TRANSFER_TIMEOUT_S,
                )
                if owned.exit_code != 0:
                    raise SandboxError(f'Could not hand over {self._workdir}: {owned.output}')
            self._setpriv, self._no_caps = setpriv, no_caps
            self._as_agent = self._drop_to(agent_uid, agent_gid, allow_sudo=agent_uid == '0')
            self._agent_drop = self._as_agent
            self._agent_namespace = ''
            self._as_agent_in_workdir = self._as_agent
            self._nsenter = nsenter
            self._agent_uid = int(agent_uid)
            self._as_verifier = self._drop_to(verifier_uid, verifier_gid, allow_sudo=solver == '1')
            self._runtime_env: dict[str, str] = {}
            if solver == '1':
                runtime = f'{_RUNTIME_DIR}/{RUNTIME_FILE}'
                sandbox.upload(RUNTIME_SOURCE.encode('utf-8'), runtime)
                # sudo runs setpriv as root so it can clear the solver's groups; the pinned
                # rule allows only this exact drop, so the verifier can't stay root with it.
                drop = shlex.split(self._drop_to(solver_uid, solver_gid))
                prefix = [sudo, '-n', '-u', 'root', '--', *drop]
                self._runtime_env = {
                    'DEEPGYM_ISOLATION': json.dumps(
                        {'kind': 'user', 'prefix': prefix, 'uid': int(solver_uid)}
                    ),
                    'DEEPGYM_RUNTIME': runtime,
                    'DEEPGYM_PYTHON': self.python,
                    'DEEPGYM_NOTES': _NOTES_DIR,
                }
            self._offline = ''
            # A public Harbor phase runs with its provider's network throughout.
            # CLI supervision and snapshot transfers still need their namespaces.
            if isolate_processes or (not sandbox.network_blocked and not public_network):
                self._make_offline_namespace()
                self._offline = f'{shlex.quote(nsenter)} --net={_NETNS} -- '
            locale = {name: self._image[name] for name in _AGENT_KEEP if self._image.get(name)}
            self._agent_env = {
                'HOME': home,
                'PATH': self._image.get('PATH') or TRUSTED_PATH,
                **locale,
            }
            self.image_env = image_variables(self._image)
            self.set_by_env: Mapping[str, str] | None = getattr(sandbox, 'set_by_env', None)
            self._verifier_base = {'DEEPGYM_AGENT_HOME': _AGENT_HOME, **locale}
            self._chdir = f'/usr/bin/env --chdir={shlex.quote(self._workdir)}'
            if self._offline and not self.vm_context:
                self._make_agent_namespace()
            # An agent with a namespace of its own enters its work directory by the path each time.
            by_path = by_path or bool(own_workdir and self._agent_namespace)
            own = vm_user is None  # else the agent has the account that the image is made for
            starts = self._starts(needs, by_path=by_path and own)
            # The last command before the agent acts. The agent owns its work directory by now,
            # which no folder on TRUSTED_PATH may lead into.
            closed = self._check_path(*starts, agent=(agent_uid, agent_gid), looks=own)
            if closed:
                self.remark = closed_path.remark(closed)
        except BaseException:
            self.close()
            raise

    @property
    def workdir(self) -> str:
        """The work directory, as it really is in the sandbox (links resolved)."""
        return self._workdir

    @property
    def command_env(self) -> dict[str, str]:
        """The variables of what the agent runs: what the image sets and its account can use, and
        HOME."""
        return {**self._usable_image_env, **self._agent_env}

    @functools.cached_property
    def _usable_image_env(self) -> dict[str, str]:
        """What the image sets, less what an account that DeepGym made can't use: with GOCACHE in
        root's home, for example, each of its builds would fail. The image may not have been made
        for that account, but for a user of its own it was."""
        if self.vm_context:
            return self.image_env
        image = for_others(self.image_env)
        others = {name: value for name, value in image.items() if name not in self._agent_env}
        parts = in_parts(others, self._workdir)
        if not (paths := paths_of(parts)):
            return others
        look = f'{self._agent_drop} sh -c {shlex.quote(REACH)} sh {shlex.join(paths)}'
        found = self.exec_trusted(look, 60)
        if found.exit_code:
            raise SandboxError(f"Could not check the image's paths: {found.output}")
        return usable(parts, found.output)

    def _drop_to(self, uid: str, gid: str, *, allow_sudo: bool = False) -> str:
        """Command prefix that drops to *uid*/*gid* here (see :func:`drop_to`)."""
        return shlex.join(drop_to(self._setpriv, uid, gid, self._no_caps, allow_sudo=allow_sudo))

    def _starts(self, needs: ImagePython, *, by_path: bool) -> list[str]:
        """Shell that refuses the sandbox unless the agent and a verifier can start a program there,
        with the prefix that their commands get, and python3 does what the run *needs*. Once the
        agent acts, one that does not start counts as a failure of the agent's, whatever the image
        lacks.

        With *by_path*, the agent has to enter its work directory by the path too. Any other agent
        starts in there, and can work below a folder that is closed to it.

        The user for code that a verifier loads is not tried here. Few verifiers need it, Docker
        blocks the sudo that starts it, and the runtime tries it before it runs any such code.
        """
        # As root first, whose python3 may keep what it loads compiled: that makes the others fast.
        load = needs.load(self._runtime_env.get('DEEPGYM_RUNTIME'))
        starts = [must_start("image's python3", load)]
        tried = [('agent', self._as_agent), ('verifier', self._as_verifier)]
        if by_path:
            above = map(str, reversed(PurePosixPath(self._workdir).parents))
            enters = shlex.join(['bash', '-c', _ENTERS, 'bash', self._workdir, *above])
            starts.append(must_start('agent', f'{self._offline}{self._as_agent} {enters}'))
            # A run starts the agent's python3 both ways, and they can find two. setpriv looks for
            # it with root's rights, so also in a closed folder on PATH. The env that enters the
            # work directory looks without them, and past such a folder tries the next.
            tried.append(('agent', self._as_agent_in_workdir))
        for user, prefix in dict.fromkeys(tried):  # In Docker both ways are the same.
            starts.append(must_start(user, f'{self._offline}{prefix} {needs.start(user)}'))
        return starts

    def _check_path(
        self, *first: str, agent: Sequence[str] = (), looks: bool = False
    ) -> str | None:
        """Refuse the sandbox unless the lines of shell *first* pass, and only root may change
        what TRUSTED_PATH finds, which root and verifiers run.

        The setup names the *agent*, by uid and gid. Then root first gets what is another
        account's there (see :mod:`~deepgym.sandboxes.sealed_path`). If it *looks* too, this
        returns which programs and packages of the image the agent can't find, if any (see
        :mod:`~deepgym.sandboxes.closed_path`).
        """
        seal, look = [_SEALED_PATH_CHECK, *TRUSTED_PATH.split(':')], ''
        if agent:
            seal[1:1] = ['--agent', *agent]
        if looks:
            env = (f'{k}={v}' for k, v in self._image.items() if v and k in closed_path.NAMES)
            words = shlex.join((_CLOSED_PATH_LOOK, *agent, self._agent_env['PATH'], *env))
            look = f' && {{ {self.python} -I -S -c {words} 2>/dev/null || :; }}'
        checked = self.exec_trusted(
            f'{"".join(first)}{self.python} -I -c {shlex.join(seal)}{look}', 60
        )
        _check_alive(checked.exit_code, self.exec_trusted)
        said = _CHECKED_PATH.fullmatch(checked.output.strip())
        if checked.exit_code != 0 or said is None:
            raise SandboxError(f'Refusing the sandbox: {checked.output}')
        return said[1]

    def only_roots(self, paths: Sequence[str]) -> list[str]:
        """Those of *paths* that nobody but root can change, a folder with what is right in it and
        a file with what is beside it. For files that follow each other in one folder it looks once,
        as a variable such as CLASSPATH can name hundreds."""
        check = f'{self.python} -I -c {shlex.quote(_SEALED_PATH_CHECK)} "$folder"'
        found = self.exec_trusted(
            f'last=; for path in {shlex.join(paths)}; do folder=$path; '
            'if [ -e "$path" ] && [ ! -d "$path" ]; then folder=${path%/*}/; fi; '
            f'if [ "$folder" != "$last" ]; then {check} >/dev/null 2>&1; sealed=$?; fi; '
            'last=$folder; if [ $sealed = 0 ]; then printf "%s\\0" "$path"; fi; done',
            60,
        )
        if found.exit_code:
            raise SandboxError(f"Could not check the image's paths: {found.output}")
        return found.output.split('\0')[:-1]

    def _make_agent_namespace(self) -> None:
        directory = f'{_STAGING_DIR}/agent-processes'
        self._agent_scope = directory
        control = f'{directory}/control.py'
        _checked('Agent containment directory', self.exec_trusted(f'mkdir -m 700 {directory}', 30))
        source = Path(__file__).with_name('_pid_namespace.py').read_bytes()
        self._sandbox.upload(source, control)
        _checked(
            'Agent PID namespace',
            self.exec_trusted(f'python3 -I {control} create {directory} {self._agent_uid}', 30),
        )
        self._agent_namespace = (
            f'{shlex.quote(self._nsenter)} --pid={directory}/pid --mount={directory}/mnt -- '
        )
        self._as_agent = self._agent_namespace + self._agent_drop
        # Joining a mount namespace moves a process to its root (setns(2)), past the cwd the
        # provider set, so commands meant for the work directory change back to it inside,
        # as the agent: root never follows a link the agent put there.
        self._as_agent_in_workdir = f'{self._as_agent} {self._chdir}'

    def check_cli(self, request: CliRequest) -> None:
        """Refuse a CLI run this sandbox will not host, before anything is staged.

        Args:
            request: The CLI process to start.

        Raises:
            SandboxError: If *request* does not opt in to a key the model can read (a host
                relay puts none in the sandbox), or the sandbox has no namespaces for a CLI agent.
            ValueError: If *request* changed since it was made and no longer passes
                :meth:`CliRequest.check_credentials`.
        """
        if not request.allow_model_credentials and request.relay is None:
            raise SandboxError(
                'CLI agents require allow_model_credentials=True: the key is model-readable'
            )
        self._require_agent_namespace()
        # A frozen request's env dict can still change, and model_copy(update=) runs no checks.
        request.check_credentials()

    def _require_agent_namespace(self) -> None:
        """Refuse a sandbox that has no namespaces for a CLI agent.

        They are made where the sandbox has a network to cut the agent off from. A provider
        that blocks the network itself (Docker) gets none, so no CLI agent can run there.
        """
        if not self._offline or (not self.vm_context and not self._agent_namespace):
            raise SandboxError('CLI egress needs a retained isolated namespace and provider egress')

    def stop_agent(self) -> None:
        """Destroy all setup and CLI descendants before grading; refuse uncertain cleanup.

        In the Harbor VM context the supervisor stops the CLI tree separately.
        Only isolated agents have a private PID namespace to tear down here.

        Raises:
            SandboxError: If the sandbox has no agent namespace, or kernel teardown or the
                no-survivor check fails.
        """
        if self.vm_context:
            # The script has returned or the CLI supervisor has reaped its tree.
            # Services launched by the VM's init can survive a snapshot.
            self.agent_stopped = True
            return
        self._require_agent_namespace()
        directory = self._agent_scope
        _checked(
            'Agent PID namespace teardown',
            self.exec_trusted(f'python3 -I {directory}/control.py stop {directory}', 30),
        )
        self.agent_stopped = True

    def check_task_limit(self) -> None:
        """Refuse a sandbox whose own hard limit on processes, which the agent's commands
        start with, is under :attr:`agent_tasks`: the agent can't set its limit there, so
        none of its commands would run (see :meth:`exec`).

        Raises:
            SandboxError: If so.
        """
        limit, wanted = self._task_limit, self.agent_tasks
        if limit is not None and wanted is not None and limit < wanted:
            raise SandboxError(
                f'This sandbox lets the agent run at most {limit} processes, under the {wanted} '
                'its commands are limited to (deepgym.session.AGENT_TASKS), so none would run'
            )

    def stop_agent_processes(self) -> None:
        """Kill every process the agent's user runs, check that none is left
        (:func:`deepgym._pid_namespace.verify_empty`, for up to :data:`_STOP_WAIT_S`), then
        remove what it left in shared memory (:func:`deepgym._shared_memory.release`).

        One ``kill -9 -1`` as that user reaches all of them at once, so none forks past it
        (as in :meth:`archive_workdir`). Unlike :meth:`stop_agent` it needs no PID namespace,
        so it works where the provider blocks the network itself (E2B).

        Raises:
            VerifierError: If the agent runs as root (a Harbor image account): its
                ``kill -9 -1`` would end every process in the sandbox, so nothing runs and
                the episode has no verdict (see :func:`failure_result`).
            SandboxError: If a process of the agent's user still runs after it, or what it
                left in shared memory can't be removed.
        """
        if self._agent_uid <= 0:
            raise VerifierError('Refusing to stop the agent: it runs as root')
        uid = str(self._agent_uid)
        verify = _standalone('_pid_namespace.py', 'verify_empty', uid, str(_STOP_WAIT_S))
        release = _standalone('_shared_memory.py', uid)
        _checked(
            'Stopping the agent processes',
            self.exec_trusted(
                f"{self._agent_drop} sh -c 'kill -9 -1' >/dev/null 2>&1; {verify} && {release}",
                _STOP_WAIT_S + 30,
            ),
        )

    def _make_offline_namespace(self) -> None:
        """Make a loopback-only network namespace and bind-mount it at ``_NETNS``.

        The holder process brings loopback up, then execs ``sleep``; waiting for that
        proves the namespace exists and is ready. The bind mount keeps it alive and
        addressable without trusting a PID that could be reused.
        """
        made = self._sandbox.exec(
            trusted(
                f'setsid unshare --net -- python3 -I -c {shlex.quote(_LOOPBACK_UP_THEN_SLEEP)} '
                '>/dev/null 2>&1 & pid=$!; '
                'for _ in $(seq 100); do '
                '[ "$(cat /proc/$pid/comm 2>/dev/null)" = sleep ] && break; sleep 0.05; done; '
                '[ "$(cat /proc/$pid/comm 2>/dev/null)" = sleep ] && '
                '[ "$(readlink /proc/$pid/ns/net)" != "$(readlink /proc/1/ns/net)" ] && '
                f'touch {_NETNS} && mount --bind /proc/$pid/ns/net {_NETNS} && '
                f'nsenter --net={_NETNS} true'
            ),
            env=self._clear,
            timeout=30,
        )
        if made.exit_code != 0:
            raise SandboxError(
                'Could not isolate the session network; the image needs util-linux '
                f'(unshare, nsenter, mount): {made.output}'
            )

    def _to_workdir(self, joint: str, *, tells: bool) -> tuple[str, str]:
        """Return the folder that a command of root's starts in, and what goes in front of it, up to
        the *joint*, to take it to the work directory or end with exit code 126. If the agent left
        no folder there, its user puts an empty one in the place, and the output *tells* of that
        first.

        Root itself changes nothing there, as a link of the agent's could lead it elsewhere. Nor
        does Linux let it enter a folder by such a link in /tmp. That is replaced as a file is: a
        verifier can't start behind every link.
        """
        if not self._remakes_folder:
            return self._workdir, ''
        folder, agent = shlex.quote(self._workdir), self._agent_drop
        told = f' && {_tells(_MADE_AGAIN, self._workdir)}' if tells else ''
        again = f'{agent} /bin/rm -f {folder}; {agent} /bin/mkdir -p {folder} && cd {folder}{told}'
        fails = f'echo {shlex.quote(f"Not run: {_NO_FOLDER}")}; (exit 126)'
        enters = f'{{ cd {folder} || {{ {again}; }}; }} 2>/dev/null || {{ {fails}; }}'
        return '/', f'{{ {enters}; }} && unset OLDPWD{joint}'

    def note_folder(self) -> None:
        """Note whether the environment's setup left a work directory that root can enter. If not,
        that is not the agent's doing. So no empty one is ever put there, and a command or a
        verifier fails as long as it can't start there."""
        entered = self.exec_trusted(f'cd {shlex.quote(self._workdir)}', 30)
        self._remakes_folder = entered.exit_code == 0

    def exec(
        self, command: str, timeout: int, env: dict[str, str] | None = None, *, offline: bool = True
    ) -> ExecResult:
        """Run *command* as the session user with the selected network, with at most
        :attr:`agent_tasks` processes and threads of that user at once, if set (see
        :data:`AGENT_TASKS`). The agent lowers its own limit, so neither the command nor
        anything it starts can raise it again.

        One that can't go on a command line, such as a long one, comes on stdin, from a file that
        only root can read and that is deleted before the command starts. If the sandbox doesn't
        take that file, as on a full disk, or has no work directory to start in, the command fails
        with exit code 126, as one that can't be started; only a failure of the provider is raised.

        Raises:
            TimeoutError: If the command exceeds *timeout* seconds.
        """
        # If /bin/sh is bash, a command on a line of its own takes the place of root's shell. That
        # shell would end at the SIGTERM of the time limit, and a command that ignores it would go
        # on without a SIGKILL.
        cwd, prefix = self._to_workdir(' || exit\n', tells=True)
        if offline:
            prefix += self._offline
        if self.agent_tasks is not None:  # a cap that can't be set runs nothing
            command = f'ulimit -u {self.agent_tasks} || exit 125\n{command}'
        if not _fits_command_line(command):
            staged = f'{_STAGING_DIR}/{uuid4().hex}'
            try:
                self._sandbox.upload(command.encode(errors='replace'), staged)
            except (SandboxDiedError, SandboxExpiredError):
                raise
            except Exception as exc:
                short = self._out_of_room()
                if is_infrastructure_failure(exc) and not short:
                    raise
                return ExecResult(126, f'Not run: {short or exc}')
            prefix = f'exec < {staged}; /bin/rm -f {staged}; {prefix}'
            command = _COMMAND_ON_STDIN
        variables = _assignments({**self.command_env, **(env or {})})
        return self._sandbox.exec(
            f'{prefix}{self._as_agent_in_workdir} /usr/bin/env -- {variables} '
            f'bash -c {shlex.quote(command)}',
            cwd=cwd,
            env=self._clear,
            timeout=timeout,
        )

    def policy_next(self) -> None:
        """Tell the sandbox that the next command is the policy's, or may run what it left there
        (see :attr:`~deepgym.sandboxes.protocol.Sandbox.policy_next`)."""
        # A backend class of the caller's own may have no sandbox here.
        if sandbox := getattr(self, '_sandbox', None):
            sandbox.policy_next = True
            answer_next(sandbox)

    def check_runs(self) -> None:
        """Ask a container whether it still runs (see
        :meth:`~deepgym.sandboxes.cli.CliContainer.check_runs`). No other sandbox is asked."""
        if check := getattr(getattr(self, '_sandbox', None), 'check_runs', None):
            check()

    def exec_input(self, command: str, data: str, timeout: float) -> ExecResult:
        """Run *command* as the session user, offline, with *data* on its stdin.

        Root uploads *data* to its private staging directory and opens it for the command,
        so the session user gets the bytes but never a path to them, and deletes it after (a
        command the timeout stops can leave it there, still root-only). The command gets
        only :data:`~deepgym.sandboxes.TRUSTED_PATH`, never the image's environment.

        Raises:
            TimeoutError: If the command exceeds *timeout* seconds.
        """
        staged = f'{_STAGING_DIR}/{uuid4().hex}'
        self._sandbox.upload(data.encode('utf-8'), staged)
        self.policy_next()
        return self._sandbox.exec(
            trusted(
                f'{self._offline}{self._as_agent_in_workdir} {command} < {staged}; '
                f'status=$?; rm -f {staged}; exit $status'
            ),
            cwd=self._workdir,
            env=self._clear,
            timeout=timeout,
        )

    def exec_root(
        self, command: str, timeout: int, *, offline: bool, env: Mapping[str, str]
    ) -> ExecResult:
        """Run a task's own *command* (such as its tests) with bash as root in the work directory.

        It gets only *env*. A startup variable of the image's (BASH_ENV, PYTHONSTARTUP, ...)
        could name a file in the work directory, so what of them it gets is up to the caller
        (see :mod:`deepgym.harbor.tests_env`). Only for a
        sandbox no agent process runs in, such as a grader's fresh one. *offline* joins the
        loopback-only namespace when the provider doesn't block the network.

        Raises:
            TimeoutError: If the command exceeds *timeout* seconds.
        """
        prefix = self._offline if offline else ''
        return self._sandbox.exec(
            f'{prefix}/usr/bin/env -i -- {_assignments(env)} /bin/bash -c {shlex.quote(command)}',
            cwd=self._workdir,
            env=self._clear,
            timeout=timeout,
        )

    def run_cli(self, request: CliRequest, on_event: EventObserver) -> CliExecution:
        """Run the CLI with fixed-provider egress and kill every agent process on exit.

        Args:
            request: CLI command and explicit model-readable credential opt-in.
            on_event: Observer returning a stop reason to terminate the CLI.

        Returns:
            Protected captured events and process termination status.

        Raises:
            SandboxError: If supervision or isolated provider transport is unavailable.
        """
        return execute_cli(self, request, on_event)

    def exec_trusted(self, command: str, timeout: float) -> ExecResult:
        """Run a harness *command* from / with an empty environment and trusted PATH.

        Harness commands use absolute paths. Teardown and the pre-snapshot check
        must still start if the agent removed or replaced its working directory.

        Raises:
            TimeoutError: If the command exceeds *timeout* seconds.
        """
        return self._sandbox.exec(trusted(command), cwd='/', env=self._clear, timeout=timeout)

    def archive_workdir(
        self,
        *,
        artifacts: _ArtifactPaths | None = None,
        apart: Sequence[str] = (),
        diagnostics: list[str] | None = None,
    ) -> bytes:
        """Kill every agent process, then return the work directory as a gzipped tar.

        The default archives the whole work directory and stores symlinks as links.
        With explicit artifacts, the unprivileged agent user reads only the selected
        regular files and directories, but none of the paths in *apart*, which go over by
        themselves. When provided, *diagnostics* receives what the packer says of each.

        Raises:
            ActionError: If the agent's work directory can't be packed (it was moved or
                replaced by a link, is over the size cap, or the disk is full): its doing.
            SandboxError: If reading the archive back fails.
        """
        staged = f'{_STAGING_DIR}/{uuid4().hex}.tgz'
        quoted = shlex.quote(self._workdir)
        # A CLI has already destroyed its PID namespace. Collect as the same uid,
        # offline, without trying to join that dead namespace or kill its users again.
        reader_user = self._offline + self._agent_drop if self.agent_stopped else self._as_agent
        if artifacts is None:
            if self._workdir == '/tmp':
                raise ActionError('archiving /tmp requires declared artifacts')
            pack = f'tar -C {quoted} -czf {staged} .'
        else:
            for path, _ in artifacts:
                check_workdir(path, self._reserved, output=True)
            reader = _artifact_command('pack', artifacts, *apart)
            pack = f'{reader_user} {reader} > {staged}'
        stop = (
            '' if self.agent_stopped else f"{self._as_agent} sh -c 'kill -9 -1' >/dev/null 2>&1; "
        )

        # ponytail: the archive comes back through exec output, so it is held in memory
        # here; a provider download() would stream it if work directories outgrow the cap.
        packed = self.exec_trusted(
            f'{stop}[ "$(realpath {quoted})" = {quoted} ] || '
            f'{{ echo "the work directory was moved or replaced by a link"; exit 1; }}; '
            f'{pack} && '
            f'size=$(wc -c < {staged}) && if [ "$size" -gt {_MAX_ARCHIVE_BYTES} ]; then '
            f'echo "the archive is $size bytes, over {_MAX_ARCHIVE_BYTES}"; '
            f'rm -f {staged}; exit 1; fi',
            _TRANSFER_TIMEOUT_S,
        )
        if packed.exit_code != 0:
            what = self._workdir if artifacts is None else ', '.join(path for path, _ in artifacts)
            raise ActionError(f'Failed to archive {what}: {packed.output}')
        if diagnostics is not None and artifacts is not None and packed.output.strip():
            diagnostics.append(packed.output.rstrip())
        encoded = self.exec_trusted(
            f'base64 {staged}; status=$?; rm -f {staged}; exit $status', _TRANSFER_TIMEOUT_S
        )
        try:
            if encoded.exit_code != 0:
                raise ValueError(encoded.output)
            return base64.b64decode(''.join(encoded.output.split()), validate=True)
        except ValueError as exc:
            raise SandboxError(f'Failed to read the archive: {exc}') from exc

    def restore_workdir(
        self,
        archive: bytes,
        *,
        artifacts: _ArtifactPaths | None = None,
        artifact_workdir: str | None = None,
        limits: tuple[int, int] | None = None,
    ) -> None:
        """Restore *archive* (from :meth:`archive_workdir`) to the grader.

        The agent user unpacks it, so a crafted archive can't write where root could.
        For the default whole work directory, root takes the files over after extraction,
        so tools that check ownership (git) trust them, and strips privileged bits. Then it
        refuses a link there that the tests must not follow (see
        :mod:`deepgym.harbor.workdir_links`). An explicit manifest overlays only the
        declared artifacts at their original paths.
        With *limits* (files, bytes), :mod:`deepgym.workdir_unpack` unpacks it in place of
        GNU tar, one parser for the checks and the unpack: it refuses a link, a device or a
        path out of the work directory, anything after the tar or its one gzip member, and,
        as each header is read, an archive that would pass either limit or take memory or
        folders past them.

        Raises:
            ActionError: If the submitted files cannot be extracted or installed, or hold a
                link the tests must not follow.
            SandboxError: If the upload or verifier setup fails.
            GraderSetupError: If preparing the empty work directory fails, the grader image
                lacks a command the restore runs, or its python3 can't check headers.
            VerifierUploadError: If it unpacks past *limits* (``truncated``).
        """
        if artifacts is not None:
            self._restore_artifacts(archive, artifacts, artifact_workdir or self._workdir)
            return
        if self._workdir == '/tmp':
            raise SandboxError('restoring /tmp requires declared artifacts')
        staged = f'{_STAGING_DIR}/{uuid4().hex}.tgz'
        quoted = shlex.quote(self._workdir)
        unpack = (
            f'tar -xzpf - -C {quoted}'
            if limits is None
            else _standalone('workdir_unpack.py', *map(str, limits), self._workdir)
        )
        links = _standalone(
            'harbor/workdir_links.py', self._workdir, self._workdir, *self._reserved
        )
        self._prepare(
            f'rm -rf {quoted} && mkdir -p {quoted} && chown {_AGENT_USER}: {quoted}', self._workdir
        )
        self._sandbox.upload(archive, staged)
        self._finish_restore(
            f'{self._as_agent} {unpack} < {staged} && '
            f'{_take_over(quoted)} && {links}; '
            f'status=$?; rm -f {staged}; exit $status',
            self._workdir,
        )

    def _prepare(self, command: str, target: str) -> str:
        """Prepare *target* with *command* before the submission is uploaded, and return what it
        printed. Preparation has no submission input, so however it fails, it is the grader's own
        failure, and the archive is never sent to a grader that failed it."""
        with graders_own(f'Failed to prepare {target}'):
            setup = self.exec_trusted(command, _TRANSFER_TIMEOUT_S)
        if setup.exit_code:
            raise GraderSetupError(f'Failed to prepare {target}: {setup.output}')
        return setup.output

    def _prepare_outputs(self, command: str, external: _ArtifactPaths, target: str) -> list[str]:
        """Prepare *target* with *command*, and return the places of *external*, the outputs
        outside the work directory, where the clean image has nothing."""
        if not external:
            self._prepare(command, target)
            return []
        look = f'printf "\\n{_FREE}" && {_artifact_command("free", external)}'
        printed = self._prepare(f'{command} && {look}', target)
        if not (said := _FREE_SAID.search(printed)):
            raise GraderSetupError(f'Failed to prepare {target}: {printed}')
        return json.loads(said[1])

    def _finish_restore(self, command: str, target: str) -> None:
        """Apply the submission, distinguishing bad files from missing grader tools."""
        try:
            result = self.exec_trusted(command, _TRANSFER_TIMEOUT_S)
        except (TimeoutError, SandboxDiedError) as exc:
            raise ActionError(f'Failed to restore {target}: {exc}') from exc
        if result.exit_code:
            message = f'Failed to restore {target}: {result.output}'
            # A command the grader image lacks, or a python3 whose tarfile the limited unpack
            # can't check headers with (SETUP_EXIT, found before it reads the archive): commands
            # resolve on TRUSTED_PATH only, never in the work directory the submission fills,
            # so nothing in it can cause either.
            if result.exit_code in (126, 127, SETUP_EXIT):
                raise GraderSetupError(message)
            if result.exit_code == LIMIT_EXIT:  # only the limited unpack exits so
                raise VerifierUploadError(message, truncated=True)
            raise ActionError(message)

    def _restore_artifacts(
        self, archive: bytes, artifacts: _ArtifactPaths, original_workdir: str
    ) -> None:
        original = PurePosixPath(check_workdir(original_workdir, self._reserved, allow_tmp=True))
        owned = []
        external = []
        for path, patterns in artifacts:
            if check_workdir(path, self._reserved, output=True) != path:
                raise SandboxError(f'noncanonical artifact path: {path}')
            source = PurePosixPath(path)
            in_workspace = original != PurePosixPath('/tmp') and source.is_relative_to(original)
            if in_workspace or source.is_relative_to(OUTPUT_DIR):
                owned.append((path, patterns))
            else:
                external.append((path, patterns))
        stage = f'{_STAGING_DIR}/{uuid4().hex}'
        payload = stage + '.tgz'
        target = ', '.join(path for path, _ in artifacts)
        # Only the original owned workspace, Harbor's own folder for outputs and places where the
        # clean image has nothing may be updated with root privileges. Whatever the image has
        # elsewhere (including shared /tmp) retains the solver's ordinary rights.
        make_stage = f'install -d -m 700 -o {_AGENT_USER} {stage}'
        free = self._prepare_outputs(make_stage, external, target)
        owned += [output for output in external if output[0] in free]
        external = [output for output in external if output[0] not in free]
        # As the agent's user, but not in its namespaces: joining those leaves the stage for /
        # (see _make_agent_namespace).
        commands = [
            'set -eu',
            f"trap 'rm -rf {stage} {payload}' EXIT",
            f'cd {stage}',
            f'{self._agent_drop} {_artifact_command("unpack", artifacts)} < {payload}',
        ]
        if external:
            installer = _artifact_command('install', external)
            commands.append(f'{self._agent_drop} {installer}')
        if owned:
            commands.append(_artifact_command('install', owned))
        self._sandbox.upload(archive, payload)
        self._finish_restore('\n'.join(commands), target)

    def write_file(self, path: str, content: bytes) -> None:
        """Write *content* to *path* under the work directory, as the session user.

        Root stages the bytes in a private directory and feeds them on stdin to a write
        done as the session user, so the agent's symlinks can't redirect a root write.

        Raises:
            ActionError: If the path is too long or the agent's own files are in the way (see
                ``_BLOCKED_ERRNOS``).
            SandboxError: If the write fails any other way.
        """
        # A name that is no UTF-8, as an old starting file's can be, has half characters here.
        if len(f'{self._workdir}/{path}'.encode('utf-8', 'surrogatepass')) >= _PATH_MAX:
            raise ActionError(f'Failed to write {path}: File name too long')
        staged = f'{_STAGING_DIR}/{uuid4().hex}'
        self._sandbox.upload(content, staged)
        done = self._feed_agent(staged, _WRITE_AS_AGENT, f'{self._workdir}/{path}')
        if done.exit_code == 3:
            raise ActionError(f'Failed to write {path}: {done.output}')
        if done.exit_code != 0:
            raise SandboxError(f'Failed to write {path}: {done.output}')

    def write_together(self, files: Sequence[File]) -> bool:
        """Write *files*, each with its path under the work directory, as :meth:`write_file` does,
        but with one command. Return whether all of them are there, which they never are with a
        provider whose sandboxes take no files together."""
        if type(self).write_file is not SandboxBackend.write_file:
            return False  # a caller's own class goes its own way
        together = getattr(self._sandbox, 'upload_together', None)
        staged = f'{_STAGING_DIR}/{uuid4().hex}'
        places = [(f'{self._workdir}/{path}', len(content)) for content, path in files]
        parts = [json.dumps(places).encode(), b'\n', *(content for content, _ in files)]
        if not together or not together([(b''.join(parts), staged)]):
            return False
        try:
            return self._feed_agent(staged, _WRITE_ALL_AS_AGENT).exit_code == 0
        except TimeoutError:  # each has as long by itself
            return False

    def _feed_agent(self, staged: str, script: str, *args: str) -> ExecResult:
        """Run the Python *script* as the session user, with the file that root *staged* as its
        stdin, and remove that file."""
        command = f'{self.python} -I -c {shlex.join([script, *args])}'
        return self.exec_trusted(
            f'{self._as_agent} {command} < {staged}; status=$?; rm -f {staged}; exit $status', 60
        )

    def list_files(self) -> dict[str, FileStat]:
        """List the regular files under the work directory and the agent's home.

        Root reads their paths, sizes and modification times, never their contents. It
        lists no link and enters no linked folder (see
        :data:`~deepgym.file_listing.LISTING_SCRIPT`).

        Returns:
            The size and modification time of each file, by absolute path.

        Raises:
            SandboxError: If the listing fails, or comes back cut or with anything else in
                it: a listing that lost files is an error, never a shorter list.
            TimeoutError: If it takes more than ``_TRANSFER_TIMEOUT_S`` seconds.
        """
        folders = shlex.join((self._workdir, _AGENT_HOME))
        listed = self.exec_trusted(
            f'{self.python} -I -S -c {shlex.quote(LISTING_SCRIPT)} {folders}', _TRANSFER_TIMEOUT_S
        )
        try:
            return parse_listing(_checked('The file listing', listed))
        except ValueError as exc:
            raise SandboxError(f'Could not read the file listing: {exc}') from exc

    def verify(self, code: str, timeout: int, env: dict[str, str] | None = None) -> VerifierOutput:
        """Run verifier *code* as the verifier user, from a file only that user can read.

        Its HOME is its own folder, which nobody but root can write: the agent's home holds
        dotfiles the agent wrote, which tools a verifier runs (git, pip, ...) would obey.
        ``DEEPGYM_AGENT_HOME`` says where the agent's home is, for verifiers that inspect it.
        The provider mixes stdout and stderr, so they are split as in the judge (see
        :func:`~deepgym.sandbox.wrap_stderr`).

        Raises:
            TimeoutError: If the verifier exceeds *timeout* seconds.
            SandboxError: If the sandbox stopped (see :class:`~deepgym.sandboxes.Sandbox`).
            VerifierUploadError: If the provider fails to take the verifier's code, or the
                verifier didn't start with too little room left to (see :mod:`deepgym._room`).
        """
        script = f'{_VERIFIER_DIR}/{uuid4().hex}.py'
        command, marker = wrap_stderr(
            f'{self._offline}{self._as_verifier} {self.python} -I {script}', _VERIFIER_DIR
        )
        self._upload_for_verifier('the verifier', code.encode('utf-8'), script)
        cwd, start = self._to_workdir(' && ', tells=False)
        done = self._sandbox.exec(
            trusted(
                f'{start}{command}; status=$?; rm -f {script}; exit $status',
                {
                    'HOME': _VERIFIER_DIR,
                    'DEEPGYM_LIMIT': str(timeout),
                    'DEEPGYM_POLICY_DIR': f'{self._workdir}{os.pathsep}{_AGENT_HOME}',
                    **self._verifier_base,
                    **self._runtime_env,
                    **(env or {}),
                },
            ),
            cwd=cwd,
            env=self._clear,
            timeout=timeout + DEADLINE_GRACE_S,
        )
        # No marker: the wrapper stopped before the verifier ran, as when it can't make its
        # temporary file (a root mktemp, see wrap_stderr) on a full disk.
        if marker not in done.output:
            if _NO_FOLDER in done.output:
                raise VerifierUploadError(f'Could not start the verifier: {_NO_FOLDER}')
            if short := self._out_of_room():
                raise VerifierUploadError(f'Could not start the verifier: {short}: {done.output}')
        return VerifierOutput(done.exit_code, *split_wrapped_output(done.output, marker))

    def disk_short(self) -> str | None:
        """See :meth:`SessionBackend.disk_short`."""
        return self._left_for('user') if self.own_disk else None

    def write_reply(self, content: bytes) -> str:
        """Upload *content* to the verifier's folder, which the agent can't enter, and
        return its path.

        Raises:
            SandboxError: If the sandbox stopped (see :class:`~deepgym.sandboxes.Sandbox`).
            VerifierUploadError: If the provider fails to take it.
        """
        path = f'{_VERIFIER_DIR}/{_FINAL_REPLY_FILE}'
        self._upload_for_verifier("the verifier's copy of the agent's reply", content, path)
        return path

    def _upload_for_verifier(self, what: str, content: bytes, path: str) -> None:
        """Upload *content* to *path* in the verifier's folder.

        Raises:
            SandboxError: If the sandbox stopped (see :class:`~deepgym.sandboxes.Sandbox`).
            VerifierUploadError: If the provider fails to take it.
        """
        try:
            self._sandbox.upload(content, path)
        except (SandboxDiedError, SandboxExpiredError):
            raise
        except Exception as exc:
            if short := self._out_of_room():
                # Not chained: the provider's error came from the full disk, not its fault.
                raise VerifierUploadError(f'Could not upload {what}: {short}: {exc}') from None
            raise VerifierUploadError(f'Could not upload {what}: {exc}') from exc

    def _out_of_room(self) -> str:
        """What the file systems the verifier writes to have left, as root counts it, for
        each one below the solution runtime's floor (see :mod:`deepgym._room`); empty if
        all have room, or if the sandbox can't say (the failure in hand then stands)."""
        return self._left_for('root') or ''

    def _left_for(self, who: Literal['root', 'user']) -> str | None:
        try:
            measured = self.exec_trusted(full_disk.measure(who, _VERIFIER_DIR), 30)
        except Exception:
            return None
        return measured.output.strip() if measured.exit_code == 0 else None

    def start_desktop(self) -> None:
        """Start the desktop with its session and apps running as the agent, offline.

        Raises:
            IncompatibleTaskError: If this provider has no desktop.
            SandboxError: If the desktop doesn't start.
        """
        self._need_desktop('Desktop environments').start(
            f'{self._offline}{self._as_agent}',
            _AGENT_HOME,
            self._agent_env['PATH'],
            self.exec_trusted,
        )
        self._agent_env['DISPLAY'] = DISPLAY

    def act(self, action: Action, *, timeout: float | None = None) -> None:
        """Apply a GUI action.

        Raises:
            IncompatibleTaskError: If this provider has no desktop.
        """
        self.policy_next()
        if timeout is None:
            self._need_desktop('GUI actions').act(action)
        else:
            self._need_desktop('GUI actions').act(action, timeout=timeout)

    def screenshot(self, *, timeout: float | None = None) -> str:
        """Return the screen as a base64 PNG.

        Raises:
            IncompatibleTaskError: If this provider has no desktop.
        """
        if timeout is None:
            return self._need_desktop('Screenshots').screenshot()
        return self._need_desktop('Screenshots').screenshot(timeout=timeout)

    def booted_image(self) -> SandboxImage:
        """Return the image the sandbox booted and its digest, as its provider reports them."""
        return self._sandbox.booted_image()

    def close(self) -> None:
        """Delete the sandbox.

        Raises:
            SandboxError: If the provider reports the delete failed; the sandbox may still exist.
        """
        if self._sandbox.delete() is False:
            raise SandboxError(f'Could not delete sandbox {self.sandbox_id}')

    def _need_desktop(self, what: str) -> DaytonaDesktop | E2BDesktop:
        """Return the desktop, or refuse *what* if this provider has none."""
        if self._desktop is None:
            raise IncompatibleTaskError(f'{what} need Daytona or E2B')
        return self._desktop


class NoSuchUserError(SandboxError):
    """Raise when the image has no account for a user that a Harbor task names."""


def _vm_account(sandbox: Sandbox, user: str) -> tuple[str, str, str]:
    """Resolve an image USER inside that VM, including a numeric UID or a group.

    Raises:
        NoSuchUserError: If the image has no such account.
        SandboxError: If the sandbox fails.
    """
    if user in ('0', 'root'):
        return '0', '0', '/root'
    account, _, group = user.partition(':')
    # An image can use a numeric UID without an entry in passwd.
    lookup = trusted(
        'set -eu\n'
        f'user={shlex.quote(account)}; group={shlex.quote(group)}\n'
        'if entry=$(getent passwd "$user"); then\n'
        '  uid=$(id -u "$user"); gid=$(id -g "$user"); home=$(echo "$entry" | cut -d: -f6)\n'
        'else uid=$user; gid=0; home=/; fi\n'
        'case "$group" in "") ;; *[!0-9]*) gid=$(getent group "$group" | cut -d: -f3) ;; '
        '*) gid=$group ;; esac\n'
        'printf "%s:%s:%s" "$uid" "$gid" "$home"'
    )
    found = sandbox.exec(lookup, env=sandbox.cleared, timeout=30)
    uid, _, rest = found.output.partition(':')
    gid, _, home = rest.partition(':')
    if found.exit_code or not uid.isdecimal() or not gid.isdecimal() or not home.startswith('/'):
        raise NoSuchUserError(f'Cannot resolve Harbor user {user!r} in the task image')
    return uid, gid, home


def _image_env(sandbox: Sandbox) -> dict[str, str]:
    """Return the image's environment (every NAME=VALUE), read NUL-delimited.

    NUL separators, not newlines, so a value with a newline can't look like two variables. A name
    has none: what stands before one is a warning of the shell's.
    """
    listed = sandbox.exec('/usr/bin/env -0', timeout=30).output
    found = (item.partition('=') for item in listed.split('\0') if '=' in item)
    return {name.rpartition('\n')[2]: value for name, _, value in found}


def check_workdir(
    workdir: str, reserved: Sequence[str] = (), *, allow_tmp: bool = False, output: bool = False
) -> str:
    """Return *workdir*, normalized, if suitable for a sandbox.

    ``.``, ``..`` and repeated slashes are resolved first (a leading ``//`` too), so no
    spelling of a protected folder slips through. This is lexical; a sandbox also checks
    where the folder really leads before handing it over.

    Args:
        workdir: The folder the agent will own, along with everything in it.
        reserved: More folders it must neither hold nor sit in.
        allow_tmp: Permit shared /tmp as a cwd for selected artifact transfer.
        output: *workdir* is an output to hand over. It may be :data:`OUTPUT_DIR` or lie in it,
            whatever *reserved* holds.

    Raises:
        ValueError: If it isn't absolute, holds /tmp, or holds or sits in a folder root
            trusts (/usr, /etc, /root, ...), DeepGym's own, or *reserved*.
    """
    if not workdir.startswith('/'):
        raise ValueError(f'Work directory {workdir!r} must be an absolute path')
    normal = '/' + posixpath.normpath(workdir).lstrip('/')
    path = PurePosixPath(normal)
    if PurePosixPath('/tmp').is_relative_to(path) and not (
        allow_tmp and path == PurePosixPath('/tmp')
    ):
        raise ValueError(f'Work directory {workdir!r} would hold /tmp')
    if output and path.is_relative_to(OUTPUT_DIR):
        return normal
    for other in (*_PROTECTED_PATHS, *map(PurePosixPath, reserved)):
        if other.is_relative_to(path) or path.is_relative_to(other):
            raise ValueError(f'Work directory {workdir!r} overlaps {other}')
    return normal


def trusted(command: str, env: Mapping[str, str] | None = None) -> str:
    """Wrap *command* to run with only *env* and :data:`~deepgym.sandboxes.TRUSTED_PATH`.

    Nothing from the image's environment (PATH, PYTHON*, LD_*) reaches it, and
    ``/usr/bin/env`` and ``/bin/sh`` are named by absolute path. ``--`` ends env's options,
    so no variable is read as one (``-S`` would run a new command).
    """
    variables = _assignments({'PATH': TRUSTED_PATH, **(env or {})})
    return f'/usr/bin/env -i -- {variables} /bin/sh -c {shlex.quote(command)}'


def _assignments(env: Mapping[str, str]) -> str:
    """*env* as arguments of env(1), quoted for a shell."""
    return shlex.join(f'{name}={value}' for name, value in env.items())


class Session:
    """Run one episode of a multi-turn environment against a live backend.

    Usage::

        with dg.session(env) as session:
            obs = session.start()
            while not session.done:
                obs, reward, done = session.step(agent(obs))
            result = session.score()
    """

    def __init__(self, env: MultiTurnEnvironment, backend: SessionBackend) -> None:
        self._env = env
        self._backend = backend
        if isinstance(backend, SandboxBackend):
            backend.cli_web_search = env.cli_web_search
            backend.agent_tasks = AGENT_TASKS if env.stop_agent_before_grading else None
        self._trajectory = Trajectory(step_verified=bool(env.step_verifier_code))
        self._obs: Observation | None = None
        self._had_room = False  # for a verifier, once the setup was done
        self._step = 0
        self._reached = False  # whether an action of the agent's was applied in the sandbox
        self._done = False
        self._cli_finalized = False
        self._step_verdict: dict[str, object] | None = None
        # The episode's result, once a failed step fixed it (see step()).
        self._failed_result: RunResult | None = None
        self._cut_short = False
        # The agent's final reply, for the final verifier, and its copy for records (see reply()).
        self._reply = ''
        self._recorded: str | None = None
        # The session's start, and the seconds spent applying the agent's actions since.
        self._opened = time.monotonic()
        self._acting_s = 0.0
        self.looked_s = 0.0
        """Seconds that the looks before the agent's first action took (see :meth:`_look`). No
        limit on the agent's time counts them."""
        # Request records of the tool writes sent, until settled (see score()).
        self._unsettled: list[JsonValue] = []
        # One sandbox, one actor at a time: concurrent step/score/close calls queue up.
        self._lock = threading.Lock()
        # Set by close() whether or not the delete succeeds (see _check_open).
        self._closed = False

    @property
    def environment(self) -> MultiTurnEnvironment:
        """A detached copy of the session environment, including an adapted Harbor task."""
        return self._env.model_copy(deep=True)

    @property
    def done(self) -> bool:
        """Whether the episode has ended."""
        return self._done

    @property
    def trajectory(self) -> Trajectory:
        """Everything that happened so far."""
        return self._trajectory

    @property
    def tools(self) -> tuple[HttpTool, ...]:
        """The API tools the environment declares, for tool-calling agents."""
        return self._env.tools

    @property
    def step_verdict(self) -> dict[str, object] | None:
        """The step verifier output of the last step (score, passed, details, ...).

        None before any step verifier ran, or if the last step got no verdict from it.

        ``exit_code`` is the verifier's exit code, in place of any key it printed by that name.
        """
        return self._step_verdict

    @property
    def failed_result(self) -> RunResult | None:
        """The result a failed step fixed (see :meth:`step`); None while no step failed."""
        return self._failed_result

    @property
    def final_reply(self) -> str:
        """The agent's final reply (see :meth:`reply`) as a record keeps it: the copy it gave
        for records, else the whole text of the file the final verifier reads, with every tool
        credential redacted as in a tool's result (see :func:`~deepgym.tools.redact`). Empty
        while the agent gave none."""
        text = self._reply if self._recorded is None else self._recorded
        # As score() writes the file: a lone surrogate in the model's text is a '?'.
        text = text.encode('utf-8', 'replace').decode('utf-8')
        return redact(text, self._env.tools, plain=True)

    @property
    def sandbox_id(self) -> str:
        """Identifier of the backing sandbox."""
        return self._backend.sandbox_id

    def booted_image(self) -> SandboxImage:
        """Return the image the backing sandbox booted and its digest, or why there is none."""
        return self._backend.booted_image()

    def list_files(self) -> dict[str, FileStat]:
        """List the regular files of the sandbox's work directory and agent home (see
        :meth:`SandboxBackend.list_files`), to tell what an episode changed on disk.

        Returns:
            The size and modification time of each file, by absolute path.

        Raises:
            DeepGymError: If the session is closed or its backend does not list files.
            SandboxError: If the listing fails or comes back cut.
        """
        with self._lock:
            self._check_open()
            # Only a sandbox lists files, and a backend class of the caller's own may be
            # older than `list_files`.
            listing: Callable[[], dict[str, FileStat]] | None = getattr(
                self._backend, 'list_files', None
            )
            if listing is None:
                raise DeepGymError('This backend does not list files')
            return listing()

    def start(self) -> Observation:
        """Write files, start the desktop, run setup, and return the first observation.

        Raises:
            DeepGymError: If the session was already started or is closed.
            IncompatibleTaskError: If the environment needs a desktop and the backend has none.
            SandboxError: If setup exits non-zero, or the sandbox's own process limit is under
                the agent's (see :meth:`SandboxBackend.check_task_limit`).
            TimeoutError: If setup exceeds ``setup_timeout``.
            ValueError: If the environment changed since it was made and no longer passes
                :meth:`~deepgym.models.MultiTurnEnvironment.check_files`.
        """
        with self._lock:
            self._check_open()
            if self._obs is not None:
                raise DeepGymError('Session already started; open a new session per episode')
            # The files dict can still change, and model_copy(update=) runs no checks.
            self._env.check_files()
            if isinstance(self._backend, SandboxBackend):
                self._backend.check_task_limit()
            env = self._env
            if env.root_service_start:
                if not isinstance(self._backend, SandboxBackend):
                    raise SandboxError('root_service_start requires an isolated SandboxBackend')
                _checked(
                    'Root service startup',
                    self._backend.exec_root(
                        env.root_service_start,
                        env.setup_timeout,
                        offline=True,
                        env={'PATH': TRUSTED_PATH},
                    ),
                )
            upload_all(
                (
                    (content.encode('utf-8') if isinstance(content, str) else content, path)
                    for path, content in env.files.items()
                ),
                lambda content, path: self._backend.write_file(path, content),
                getattr(self._backend, 'write_together', None),
            )
            # Windows, and a backend class of the caller's own, may have no such method.
            note_folder = getattr(self._backend, 'note_folder', lambda: None)
            if env.root_service_start:
                note_folder()
            if env.desktop:
                self._backend.start_desktop()
            output = ''
            if env.setup_script:
                output = _checked(
                    'Setup script', self._backend.exec(env.setup_script, env.setup_timeout)
                )
            if env.setup_code:
                output = _checked(
                    'Setup code', self._run_python('_setup.py', env.setup_code, env.setup_timeout)
                )
            if env.setup_script or env.setup_code:
                note_folder()
            self._obs = self._observe(output, done=False)
            if env.final_verifier_code:
                self._had_room = self._disk_short() == ''
            return self._obs

    def step(
        self, action: Action, *, timeout: float | None = None, only_done_ends: bool = False
    ) -> StepResult:
        """Apply one action and return the new observation, step reward, and done flag.

        The new observation (with its screenshot) is taken before the step verifier runs,
        and the step is recorded only once both are in. A step that fails any other way
        than a rejected action ends the episode: the action may have changed the sandbox, so
        it stays on the record, with no step reward and no retry. :meth:`score` then reports
        what :func:`failure_result` makes of the failure: no verdict only where it is
        ours for certain and the agent didn't use the sandbox up, else a judged 0. A step
        verifier that times out after reading the agent's output gives the step a judged 0
        (``solution_timeout``) instead, and the episode goes on.

        A tool action's arguments are checked against its declared tool before it counts
        as a step. Only an explicit ``done`` ends an episode of tool actions: their output
        is the app's, so a DONE line in it never does. With ``only_done_ends`` the same goes
        for every action, for an agent that says itself when it is done: a file that it
        reads may hold such a line. What a command stopped at its limit had printed ends
        nothing either.

        An environment's ``max_steps``, when set, ends the episode after that step. If the
        agent did not end it there itself, :meth:`score` still grades the state reached,
        with ``truncated`` set.

        ``timeout`` bounds agent execution and the following screenshot by one remaining
        wall-time deadline. Desktop overrides need a backend that takes them
        (``desktop_deadlines``). Verifier time is separate, and so is the look before the
        first action (:attr:`looked_s`); provider transport can take its own cleanup grace
        after a deadline.

        Raises:
            DeepGymError: If the session is not running or is closed.
            ActionError: If the action is not allowed here, names no declared tool or has
                arguments its tool rejects, writes to a path that no file can have, the
                desktop rejects it, or the agent's own files are in the way of a write (the
                episode goes on, unless they blocked the step's output file).
            VerifierError: If the step verifier fails, gives no verdict, or times out before
                it reads the agent's output.
            SandboxError: If the sandbox fails to apply the action, take the screenshot or
                run the step verifier.
        """
        if timeout is not None and (not math.isfinite(timeout) or timeout <= 0):
            raise ValueError('Step timeout must be finite and positive')
        deadline = time.monotonic() + timeout if timeout is not None else None
        with self._lock:
            self._check_open()
            if self._obs is None or self._done:
                raise DeepGymError('Session is not running; call start() or open a new session')
            if action.action_type not in self._env.allowed_actions:
                raise ActionError(
                    f'Action {action.action_type!r} not allowed here. '
                    f'Allowed: {sorted(self._env.allowed_actions)}'
                )
            if action.action_type == 'cli':
                raise ActionError('CLI actions can only be executed through Session.run_cli')
            if timeout is not None and self._env.desktop and not self._desktop_deadlines:
                raise ActionError('Desktop deadline overrides need a backend that takes them')
            try:
                action.check_path()
            except ValueError as exc:
                raise ActionError(str(exc)) from exc
            call = self._tool_call(action) if action.action_type == 'tool' else None

            self._step += 1
            self._step_verdict = None
            try:
                deadline = self._look(deadline)
                output, exit_code = self._apply(action, timeout=_remaining(deadline), call=call)
            except ActionError:
                raise
            except BaseException as exc:
                failed = self._charged(exc) if self._sent(action) else exc
                self._end(action, None, failed)
                raise failed
            # A command stopped at its limit has no exit code, and what it had printed ends nothing:
            # a DONE there may be a build's, before the server that it starts.
            finished = action.action_type == 'done' or (
                action.action_type != 'tool'
                and exit_code is not None
                and not only_done_ends
                and _signals_done(output)
            )
            at_limit = self._env.max_steps is not None and self._step >= self._env.max_steps
            done = finished or at_limit
            observation: Observation | None = None
            try:
                observation = self._observe(
                    output, done=done, exit_code=exit_code, timeout=_remaining(deadline)
                )
                reward = self._step_reward(action, output) if self._env.step_verifier_code else 0.0
                open_now.check_not_interrupted()
            except BaseException as exc:
                # Here an ActionError means the agent's own files blocked the step's output.
                failed = self._charged(exc) if self._sent(action) else exc
                self._end(action, observation, failed)
                raise failed
            if action.action_type == 'done' and action.content:
                self._reply, self._recorded = action.content, None
            if at_limit and not finished:  # the step limit ended it, not the agent
                self._cut_short = True
            self._record(action, observation, reward=reward, done=done)
            return StepResult(observation, reward, done)

    def reply(self, text: str, *, recorded: str | None = None) -> None:
        """Keep *text* as the agent's final reply: what it said when it finished, apart from
        anything it did in the sandbox.

        :meth:`score` hands it to the final verifier in the file ``DEEPGYM_FINAL_REPLY``
        names, so a task can be graded on the answer the agent gave. The agent harnesses
        call this with their reply; a ``done`` action's content counts the same way, for an
        episode driven through :meth:`step`. The last reply given is kept. *recorded*, when
        given, is the copy records keep in its place (:attr:`final_reply`, a trace's): the
        CLI agents give their reply with only their run's own secrets redacted, and this
        copy redacted against all their run printed.
        """
        with self._lock:
            self._reply, self._recorded = text, recorded

    def run_cli(self, request: CliRequest, on_event: EventObserver) -> CliExecution:
        """Record one real CLI action with nested events, without replaying its commands.

        CLI agents require shell access and SandboxBackend. Completion is explicit:
        stdout DONE lines do not stop supervision. All dgagent processes, including its
        desktop, are killed before returning, so the final observation is text-only.
        Unless the environment sets ``cli_web_search``, the CLI is started without its web
        search tool: the recorded action holds the command line with that switch, and the
        observation's metadata says whether web search was on.

        Args:
            request: CLI process and opt-in for model-readable provider credentials.
            on_event: Return a stop reason when parsed events exceed the caller's budget.

        Returns:
            Captured stdout, events, exit code, and any budget stop reason.

        Raises:
            DeepGymError: If the session is not running or is closed.
            IncompatibleTaskError: If the environment disallows shell execution or CLI provider
                egress, or web search is off and the command line does not start the CLI itself.
            SandboxError: If the backend cannot isolate or supervise the CLI safely. A run
                refused before it starts (:meth:`SandboxBackend.check_cli`) records no step
                and leaves the session running.
            ValueError: If the request changed since it was made and no longer passes its
                checks. It is refused the same way: no step, and the session stays running.
        """
        with self._lock:
            self._check_open()
            if self._obs is None or self._done:
                raise DeepGymError('Session is not running; call start() or open a new session')
            if not {'bash', 'cli'} & self._env.allowed_actions:
                raise IncompatibleTaskError('CLI agents require bash or cli in allowed_actions')
            if not self._env.cli_provider_egress:
                raise IncompatibleTaskError(
                    'CLI provider egress is disabled; set cli_provider_egress=True on the '
                    'environment before creating the session'
                )
            if not isinstance(self._backend, SandboxBackend):
                raise SandboxError('CLI agents require an isolated SandboxBackend')
            # Refused before a step is recorded: no CLI ran, so the policy has not acted.
            self._backend.check_cli(request)
            if not self._env.cli_web_search:
                request = without_web_search(request)
            request = request.model_copy(update={'first_action': not self._trajectory.steps})
            action = Action(action_type='cli', content=shlex.join(request.argv))
            self._step += 1
            self._step_verdict = None
            started = time.monotonic()
            events: list[dict[str, JsonValue]] = []

            def observe(event: dict[str, JsonValue]) -> str | None:
                events.append(event)
                return on_event(event)

            try:
                try:  # what the run hid joins the trajectory's, also when it fails
                    with hidden_into(self._trajectory.hidden):
                        result = self._backend.run_cli(request, observe)
                finally:  # counted before a failure is judged: the lifetime rule reads it
                    self._acting_s += time.monotonic() - started
                self._cli_finalized = True
                action = action.model_copy(update={'events': result.events})
                observation = Observation(
                    content=result.output,
                    step=self._step,
                    done=True,
                    metadata={
                        'exit_code': result.exit_code,
                        'stop_reason': result.stop_reason,
                        'cli_version': result.cli_version,
                        **(
                            {'reasoning_effort': result.reasoning_effort}
                            if result.reasoning_effort
                            else {}
                        ),
                        **({'relay_full': True} if result.relay_full else {}),
                        'version_source': VERSION_SOURCE,
                        'version_error': result.version_error,
                        'web_search': self._env.cli_web_search,
                    },
                )
                reward = (
                    self._step_reward(action, result.output)
                    if self._env.step_verifier_code
                    else 0.0
                )
                open_now.check_not_interrupted()
                self._record(action, observation, reward=reward, done=True)
                return result
            except BaseException as exc:
                action = action.model_copy(update={'events': tuple(events)})
                self._end(action, None, exc)
                raise

    def finalize_cli(self) -> None:
        """Stop the CLI episode's agent population even when no CLI was launched.

        The shared backend teardown includes setup descendants. Successful runtime
        execution already performed it; no extra action or reward is recorded here.
        GUI agents never call this method, so their desktops survive normal scoring.
        Already-ended episodes retain their terminal observation, including unknown state.

        Once the agent has acted, a stop that fails ends the episode as a failed step does
        (see :func:`failure_result`): with no verdict if the provider or the network failed,
        else the agent's judged 0, since its own processes may be why. The failure is then
        logged, not raised, and nothing more is verified in the sandbox. An episode a failed
        run already ended keeps that run's result the same way.

        Raises:
            DeepGymError: If the session is closed.
            SandboxError: If containment is unavailable, or cannot be stopped before the
                agent acted. The stored failure has no verdict and prevents subsequent
                verification.
        """
        with self._lock:
            self._check_open()
            if self._cli_finalized:
                return
            was_done = self._done
            self._done = True
            try:
                if not isinstance(self._backend, SandboxBackend):
                    raise SandboxError('CLI finalization requires an isolated SandboxBackend')
                self._stop_agent(self._backend)
            except BaseException as exc:
                if self._failed_result is None or not isinstance(exc, Exception):
                    self._failed_result = error_result(exc, self.sandbox_id)
                    raise
                # A failed run, or a stop that failed after the agent acted, fixed the result
                # already, and nothing more is verified here: the stop's failure is logged.
                logger.warning('Could not stop an ended episode: %s', type(exc).__name__)
                return
            self._cli_finalized = True
            if not was_done and self._obs is not None:
                self._obs = self._obs.model_copy(update={'done': True})
                self._trajectory.final_observation = self._obs

    def _stop_agent(self, backend: SandboxBackend) -> None:
        """Stop the agent's processes; a stop that fails once the agent has acted fixes the
        episode's result as a failed step does (see :meth:`finalize_cli`), then raises."""
        try:
            backend.stop_agent()
        except Exception as exc:
            if self._failed_result is None and self._trajectory.steps:
                self._failed_result = self._failure(exc)
            raise

    def abandon(
        self, error_type: Literal['provider_error', 'setup_error', 'model_mismatch'], detail: str
    ) -> None:
        """End the episode with no verdict: it stopped through nothing the policy did.

        That is the model provider failing, or refusing the task before any model output
        (``provider_error``), the agent harness never starting the model (``setup_error``)
        or another model than the one requested answering (``model_mismatch``).
        :meth:`score` then returns that result without running the verifier: whatever
        state the policy reached, it didn't finish. A step that failed first keeps its own
        result.
        """
        with self._lock:
            if self._failed_result is None:
                self._failed_result = RunResult(
                    score=0.0,
                    passed=False,
                    output=f'Not graded: {detail}',
                    stderr='',
                    exit_code=1,
                    execution_time_ms=0.0,
                    sandbox_id=self.sandbox_id,
                    error_type=error_type,
                )
            self._done = True

    def cut_short(self) -> None:
        """Mark the episode as cut short at a bound (a turn, time or cost budget or the output
        limit ran out, or the provider ended a reply at a token limit): :meth:`score` still
        grades it, with ``truncated`` set. An episode the environment's ``max_steps`` ended
        is marked by :meth:`step` itself."""
        with self._lock:
            self._cut_short = True

    def score(self) -> RunResult:
        """Run the final verifier against the current state.

        An episode that a failed step ended (see :meth:`step`) keeps the result that step
        fixed, with the failure as its ``error_type``; the final verifier doesn't run. A
        sandbox that dies under the final verifier is the agent's doing once it has acted
        (a judged 0); before any action, it has no verdict. So is a verifier that times out
        after reading the agent's output (``solution_timeout``), and a provider lifetime the
        agent's own actions ran out (see :meth:`_ran_out_the_clock`).

        The verifier finds the agent's final reply (see :meth:`reply`) in the file that
        ``DEEPGYM_FINAL_REPLY`` names: always there, empty when the agent gave none, and where
        the agent can't write. Reading it is reading the agent's output, as reading its
        work directory is, also when the agent replied without acting in the sandbox. A reply
        is not an action there, though: for an agent that replied and took no action, a
        sandbox that dies and a timeout whose output was lost have no verdict, as before any
        action. A ``done`` action is an action, also when it carries the reply.

        With the environment's ``stop_agent_before_grading``, every process the agent left
        running is killed before the verifier runs (see
        :meth:`SessionBackend.stop_agent_processes`). A stop that fails is the agent's judged
        0 once it has acted, unless the provider or the network failed (see
        :func:`failure_result`); before, it has no verdict. A verifier that finds the disk
        full (``sandbox_full``) is the agent's judged 0 the same way: the agent shares that
        disk and may have filled it. Any other failure to start the agent's code there stays
        the machine's (``sandbox_error``), with no verdict. A verifier that itself fails for lack
        of space is the agent's judged 0 if the sandbox has a disk of its own (E2B's) that is too
        full when grading begins and had room after the setup, and the agent sent an action to it.

        Every tool write sent may still change the app after its response (a queued job, a
        write whose runner was stopped), so the environment's ``root_tool_settle`` settles
        them first. If it can't (none declared, or it fails), the episode gets no verdict
        (``unsettled_write``), whatever the verifier would say, and the verifier doesn't run.

        Raises:
            DeepGymError: If the session is closed.
            VerifierError: If, before it read the agent's output, the verifier timed out or
                its output is not valid protocol JSON or isn't backed by its exit code; or its
                code couldn't be uploaded. After, any of these is the agent's judged 0
                (``solution_error``), but for the agent's code failing to launch.
            TimeoutError: If the verifier timed out and the provider returned nothing.
            GraderSetupError: If a grader the backend restores the agent's files in fails on
                its own; no verdict (see :func:`failure_result`).
        """
        with self._lock:
            result = self._stamped(self._score())
        open_now.check_not_interrupted()
        return result

    def _score(self) -> RunResult:
        """:meth:`score`, under its lock."""
        if self._failed_result is not None:  # fixed already: no sandbox needed
            return self._failed_result
        self._check_open()
        if not self._env.final_verifier_code:
            return RunResult(
                score=0.0,
                passed=False,
                output='No final verifier provided',
                stderr='',
                exit_code=0,
                execution_time_ms=0.0,
                sandbox_id=self.sandbox_id,
                error_type='no_verifier',
            )
        if unsettled := self._settle():
            return _unsettled_result(unsettled, self._unsettled, self.sandbox_id)
        start = time.perf_counter()
        acted = self._acted
        if self._env.stop_agent_before_grading:
            try:
                self._backend.stop_agent_processes()
            except Exception as exc:
                return self._failure(exc) if acted else error_result(exc, self.sandbox_id)
        mark = uuid4().hex
        full = self._disk_short() if self._had_room and self._sent() else None
        try:
            code = self._env.final_verifier_code
            # Always valid UTF-8: a lone surrogate in the model's text is written as '?'.
            reply = self._backend.write_reply(self._reply.encode('utf-8', 'replace'))
            # A reply is output the verifier can read, but never an action in the sandbox.
            (exit_code, stdout, stderr), consulted = self._verify(
                code,
                mark,
                {
                    _FINAL_REPLY_ENV: reply,
                    'DEEPGYM_WITNESS': 'files' if self._env._watched else '0',
                },
                sent=self._sent(),
                acted=acted,
                replied=bool(self._reply),
            )
        except SandboxDiedError as exc:
            if not acted:
                return error_result(exc, self.sandbox_id)
            return self._failure(exc)
        except VerifierUploadError as exc:
            if not acted:
                raise VerifierError(str(exc)) from exc
            self._cut_short = self._cut_short or exc.truncated
            return self._failure(self._charged(exc))
        except Exception as exc:
            # The clock is read once: a second read could fall on the other side of the line.
            if acted and self._ran_out_the_clock(exc):
                return failure_result(exc, self.sandbox_id, exhausted=True)
            raise
        stderr = stderr.strip()
        elapsed_ms = (time.perf_counter() - start) * 1000
        try:
            verdict = parse_verifier_output(stdout, f'exit_code={exit_code} stderr: {stderr!r}')
            result = build_run_result(
                verdict, elapsed_ms, self.sandbox_id, stderr=stderr, exit_code=exit_code
            )
        except VerifierError as exc:
            if not consulted or _launch_failed(stdout):
                raise
            result = _failed_after_reading(exc, elapsed_ms, self.sandbox_id, stderr)
        if acted and result.error_type == 'sandbox_full':
            # The disk the verifier's runs write to is the agent's too (see SandboxFullError).
            return self._failure(SandboxError(f'{result.error_type}: {result.output}'))
        if consulted and not result.has_verdict and result.error_type != 'sandbox_error':
            detail = VerifierError(f'{result.error_type}: {result.output}')
            return _failed_after_reading(detail, elapsed_ms, self.sandbox_id, stderr)
        if full and full_disk.crashed_for_space(result):
            return self._disk_was_full(full, result)
        result._execution_nonce = mark
        return result

    def _disk_short(self) -> str | None:
        """The backend's :meth:`SessionBackend.disk_short`, if it has one."""
        measure = getattr(self._backend, 'disk_short', None)
        return measure() if measure else None

    def _disk_was_full(self, left: str, crashed: RunResult) -> RunResult:
        """The agent's judged 0 for a verifier that *crashed* for lack of space, on a disk that the
        agent's actions may have filled, which had that much *left*."""
        why = full_disk.JUDGED_0.format(left=left, said=crashed.output)
        return self._failure(SandboxError(why)).model_copy(update={'stderr': crashed.stderr})

    def _stamped(self, result: RunResult) -> RunResult:
        """*result*, with the lifetime the provider granted the sandbox, if it sets one, with
        the setup's remark on the image, which the model never reads, and with how the
        agent's actions were isolated: a :class:`LocalBackend`
        runs them as plain host processes (``none``), whatever its verifier isolates. A
        sandbox provider's result keeps None: there they run as a separate user."""
        if self._cut_short:
            result = result.model_copy(update={'truncated': True})
        if isinstance(self._backend, SandboxBackend) and self._backend.remark:
            lines = filter(None, (self._backend.remark, result.stderr))
            result = result.model_copy(update={'stderr': '\n'.join(lines)})
        # A backend class of the caller's own may be older than `sandbox_lifetime_s`.
        lifetime: int | None = getattr(self._backend, 'sandbox_lifetime_s', None)
        if lifetime is not None:
            result = result.model_copy(update={'sandbox_lifetime_s': lifetime})
        if isinstance(self._backend, LocalBackend):
            return result.model_copy(update={'isolation': 'none'})
        return result

    def close(self) -> None:
        """Release the backend, waiting for any in-flight step to finish.

        The session counts as closed from here on, even if the delete fails, so a call
        queued behind this one is refused (see :meth:`_check_open`). Calling close() again
        retries a failed delete.
        """
        with self._lock:
            self._closed = True
            self._backend.close()

    def __enter__(self) -> Session:
        return self

    def __exit__(self, *args: object) -> None:
        """Close the session; a failed delete is logged, never traded for the body's outcome.

        An explicit close() raises instead, for callers that retry it (the API server).
        """
        try:
            self.close()
        except SandboxError:
            logger.warning(
                'Could not delete sandbox %s; it may still exist\n%s',
                self.sandbox_id,
                error_trace(),
            )

    def _check_open(self) -> None:
        """Refuse to use the backend after close(): its sandbox may be deleted, and a step
        failing there would be scored as the agent's doing when it was the host's.

        Raises:
            SessionClosedError: If the session is closed.
        """
        if self._closed:
            raise SessionClosedError('Session is closed; open a new session')

    @property
    def _desktop_deadlines(self) -> bool:
        """Whether the backend's act and screenshot take a timeout (see
        :attr:`SessionBackend.desktop_deadlines`); a backend class of the caller's own may
        leave the attribute out."""
        return getattr(self._backend, 'desktop_deadlines', False)

    def _look(self, deadline: float | None) -> float | None:
        """Look whether the sandbox still runs, as long as the agent has sent nothing there. Return
        *deadline*, later by the time that this took.

        Raises:
            SandboxUnreachableError: If it has stopped, which is no doing of the agent's then.
        """
        if self._reached:
            return deadline
        started = time.monotonic()
        if isinstance(self._backend, SandboxBackend):
            self._backend.check_runs()
        took = time.monotonic() - started
        self.looked_s += took
        return None if deadline is None else deadline + took

    def _apply(
        self,
        action: Action,
        *,
        timeout: float | None = None,
        call: dict[str, JsonValue] | None = None,
    ) -> tuple[str, int | None]:
        """Execute *action*; return its text output and exit code (None if not a command).

        A tool action sends *call*, from :meth:`_tool_call`. Its time, however it ends,
        counts as the agent's (see :meth:`_ran_out_the_clock`).
        """
        remaining = timeout
        timeout = (
            min(timeout, self._env.timeout_per_step)
            if timeout is not None
            else self._env.timeout_per_step
        )
        if action.action_type not in NON_ACTING:
            self._reached = True
        started = time.monotonic()
        try:
            try:
                match action.action_type:
                    case 'code':
                        exit_code, output = self._run_python(
                            '_step.py', action.content, timeout, by_agent=True
                        )
                        return output, exit_code
                    case 'bash':
                        self._policy_next()
                        exit_code, output = self._backend.exec(action.content, timeout)
                        return output, exit_code
                    case 'write_file':
                        self._backend.write_file(str(action.path), action.content.encode('utf-8'))
                        return f'wrote {action.path}', None
                    case 'tool':
                        assert call is not None
                        return self._send(call, timeout)
                    case 'wait':
                        time.sleep(min(action.amount, timeout))
                        return '', None
                    case 'done' | 'screenshot':
                        return '', None
            except TimeoutError as exc:
                printed = exc.output if isinstance(exc, SandboxTimeoutError) else ''
                return f'{_until_stopped(printed)}[timed out after {timeout}s]', None
            if remaining is not None and self._desktop_deadlines:
                # The desktop bounds it by its own step deadline, which a long type extends.
                self._backend.act(action, timeout=remaining)
            else:
                self._backend.act(action)
            return '', None
        finally:
            self._acting_s += time.monotonic() - started

    def _tool_call(self, action: Action) -> dict[str, JsonValue]:
        """Return the request *action* sends with its declared tool (see HttpTool.prepare).

        Raises:
            ActionError: If no declared tool has its name, or the tool rejects its arguments.
        """
        tool = next((tool for tool in self._env.tools if tool.name == action.tool), None)
        if tool is None:
            names = sorted(tool.name for tool in self._env.tools)
            raise ActionError(f'No tool named {action.tool!r}. Declared: {names}')
        try:
            return tool.prepare(action.arguments)
        except ValueError as exc:
            raise ActionError(f'Tool {tool.name!r} rejected the call: {exc}') from exc

    def _send(self, request: Mapping[str, JsonValue], timeout: float) -> tuple[str, int | None]:
        """Send *request* from the sandbox; return the runner's record of it and its exit code.

        The request reaches the constant runner command as data on its stdin, never through
        a file or argument the agent user could read or change, and every tool's header
        values are redacted from what comes back. It is never retried: a runner the timeout
        stops reports no response, and a mutation it may have sent is recorded as uncertain.

        A mutation counts as unsettled from before it is sent until :meth:`score` settles
        it, since neither a response nor a stopped runner shows the app is done with it;
        only a runner that proves it never connected clears it.
        """
        if request['mutation']:
            self._unsettled.append(request['record'])
        command = run_command(self._backend.python)
        try:
            exit_code, output = self._backend.exec_input(command, json.dumps(request), timeout)
        except TimeoutError:
            exit_code = None
            output = lost_response(request, f'the request was stopped after {timeout}s')
        if request['mutation'] and _never_sent(output):
            self._unsettled.pop()
        return redact(output, self._env.tools), exit_code

    def _settle(self) -> str | None:
        """Settle the tool writes sent with the environment's ``root_tool_settle``; return
        why they stay unsettled, or None once none are.

        Only the environment's own reconciliation settles them: an app may still apply a
        write it answered (queued it, say) or whose runner was stopped, and a model's later
        reads prove nothing.
        """
        if not self._unsettled:
            return None
        command, timeout = self._env.root_tool_settle, self._env.setup_timeout
        if not command:
            return 'the environment declares no root_tool_settle'
        try:
            if isinstance(self._backend, SandboxBackend):
                settled = self._backend.exec_root(
                    command, timeout, offline=True, env={'PATH': TRUSTED_PATH}
                )
            else:
                settled = self._backend.exec(command, timeout)
        except TimeoutError:
            return f'root_tool_settle timed out after {timeout}s'
        except DeepGymError as exc:  # the sandbox failed under it: nothing is proven
            return f'root_tool_settle failed: {type(exc).__name__}'
        if settled.exit_code != 0:
            return f'root_tool_settle exited {settled.exit_code}'
        self._unsettled.clear()
        return None

    def _policy_next(self) -> None:
        """Tell the sandbox, if there is one, that the next command is the agent's, or may run what
        it left there."""
        if isinstance(self._backend, SandboxBackend):
            self._backend.policy_next()

    def _run_python(
        self, filename: str, code: str, timeout: float | None = None, *, by_agent: bool = False
    ) -> ExecResult:
        """Run *code*, the agent's or the environment's, from *filename* in the work directory."""
        self._backend.write_file(filename, code.encode('utf-8'))
        if by_agent:
            self._policy_next()
        return self._backend.exec(
            f'{self._backend.python} {filename}', timeout or self._env.timeout_per_step
        )

    def _end(self, action: Action, observation: Observation | None, exc: BaseException) -> None:
        """End the episode after *action*'s step failed with *exc* (see :func:`failure_result`).

        The action may have changed the sandbox, so it is recorded, with no step reward.
        *observation* is the one taken after the action, if any.
        """
        self._failed_result = self._failure(exc)
        if observation is not None:
            observation = observation.model_copy(update={'done': True})
        self._record(action, observation, reward=None, done=True)

    def _record(
        self,
        action: Action,
        observation: Observation | None,
        *,
        reward: float | None,
        done: bool,
    ) -> None:
        """Append the step to the trajectory; *observation* becomes the current one.

        A step without a verdict (*reward* None) adds no step reward, never a 0. A failed
        step may have no *observation*; then the episode's final observation is None, not
        the one from before the action.
        """
        self._trajectory.steps.append((self._obs, action))
        if reward is not None:
            self._trajectory.step_rewards.append(reward)
            self._trajectory.total_reward += reward
        self._done = done
        if observation is not None:
            self._obs = observation
        if done:
            self._trajectory.final_observation = observation

    def _observe(
        self, output: str, *, done: bool, exit_code: int | None = None, timeout: float | None = None
    ) -> Observation:
        screenshot = None
        if self._env.desktop:
            if timeout is not None and self._desktop_deadlines:
                screenshot = self._backend.screenshot(timeout=timeout)
            else:
                screenshot = self._backend.screenshot()
        return Observation(
            content=output,
            step=self._step,
            done=done,
            screenshot=screenshot,
            metadata=None if exit_code is None else {'exit_code': exit_code},
        )

    def _step_reward(self, action: Action, output: str) -> float:
        """Run the step verifier on the *output* of *action* and return its score in [0, 1].

        Only its stdout counts, so warnings on stderr can't break the plain-float form.

        Raises:
            InvalidScoreError: If the score is NaN, infinite, or outside [0, 1].
            VerifierError: If, before it read the agent's output, the step verifier times
                out, prints neither a float nor JSON with a score, doesn't exit cleanly (see
                :func:`check_exit`), or reports its own failure (exit 2, or an
                ``error_type`` that isn't the model's fault; see
                :func:`~deepgym.models.is_verdict`). After, any of these is the step's judged
                0 (``solution_error``), but for the agent's code failing to launch.
        """
        self._backend.write_file(_STEP_OUTPUT, output.encode('utf-8'))
        try:
            (exit_code, stdout, _), consulted = self._verify(
                self._env.step_verifier_code,
                uuid4().hex,
                {'STEP_OUTPUT_PATH': _STEP_OUTPUT, 'STEP_NUMBER': str(self._step)},
                sent=self._sent(action),
            )
        except TimeoutError as exc:
            raise VerifierError(f'Step verifier timed out at step {self._step}') from exc
        try:
            return self._step_score(exit_code, stdout.strip())
        except VerifierError as exc:
            if not consulted or _launch_failed(stdout):
                raise
            details = f"The step verifier failed after reading the agent's output: {exc}"
            verdict = _judged_zero(details, 'solution_error').verifier_result
            self._step_verdict = {**verdict.model_dump(), 'exit_code': 1}
            return 0.0

    def _step_score(self, exit_code: int, stdout: str) -> float:
        """Return the score in the step verifier's *stdout* (see :meth:`_step_reward`)."""
        json_str = _extract_json_line(stdout)
        try:
            data = read_json_whole(json_str) if json_str else {'score': float(stdout)}
            value = data['score']
        except (ValueError, TypeError, KeyError) as exc:
            raise VerifierError(
                f'Step verifier output unparseable at step {self._step}: {stdout!r}'
            ) from exc
        score = checked_score(value)
        check_exit(exit_code, score, data.get('passed'))
        error_type = data.get('error_type')
        if not isinstance(error_type, str | None) or not is_verdict(exit_code, error_type):
            raise VerifierError(
                f'Step verifier gave no verdict at step {self._step}: exit code {exit_code}, '
                f'error_type {error_type!r}, details {data.get("details")!r}'
            )
        self._step_verdict = {**data, 'exit_code': exit_code}
        return score

    def _verify(
        self,
        code: str,
        mark: str,
        env: dict[str, str] | None = None,
        *,
        sent: bool,
        acted: bool = True,
        replied: bool = False,
    ) -> tuple[VerifierOutput, bool]:
        """Run session verifier *code* against the sandbox as it stands.

        It gets a fresh ``DEEPGYM_CONSULTED`` mark in its code (see :func:`_guarded`). It
        prints the mark plus ``:start`` before any of its code runs, and the mark itself once
        the agent's output is in play (it read the agent's work directory or final reply, ran
        a program in that directory or on the agent's files, or started the agent's code, see
        :func:`~deepgym.verifier_template.guard_crashes`). Both come as ``\\n<line>\\n`` and
        are cut from its stdout exactly, so what it printed reads as if they weren't there. The
        second can come as ``<mark>:past`` instead (see :func:`~deepgym.sandbox.without_past`).
        That says nothing if the verifier ended with exit code 0, unless the agent has printed
        DeepGym's own line too (see :func:`~deepgym.sandbox.ended_twice`).
        After the mark, a timeout is the agent's judged 0 (``solution_timeout``, as in a single
        run, see :func:`~deepgym.sandbox.solution_timeout`), and so is the verifier being
        killed (``solution_error``). A judged 0 comes back as if the verifier had printed it.
        The mark counts only when there is output of the agent's to read: it *acted*, or it
        *replied* (a final verifier is handed the reply). Before either, the work directory
        holds only what the environment put there, so neither failure is the agent's doing
        (a :class:`VerifierError`).

        A timeout whose output the backend lost (no start line) shows nothing of what the
        verifier read. Once the agent *acted* in the sandbox it may be why, so that is its
        judged 0 too (``policy_sandbox_failure``). A reply alone is no action there: then
        the lost output is the provider's failure, and there is no verdict.

        A verifier that was killed before the mark may have ended with its sandbox. So once an
        action of the agent's was *sent* there, the sandbox is asked whether it still runs.

        Returns:
            What the verifier printed, and whether it read the agent's output.

        Raises:
            VerifierError: If DeepGym couldn't prepare the verifier (see :func:`_guarded`), or
                it timed out before the mark, failed in any of these ways before the agent
                acted or replied, or timed out with its output lost before the agent acted.
            SandboxDiedError: If the sandbox stopped.
        """
        consulted, started, past = f'\n{mark}\n', f'\n{mark}:start\n', f'{mark}:past'
        timeout = self._env.timeout_per_step
        if self._reached:
            self._policy_next()
        try:
            exit_code, stdout, stderr = self._backend.verify(
                _guarded(code, mark), timeout, _call_limit(code) | (env or {})
            )
        except SandboxTimeoutError as exc:
            if (acted or replied) and (consulted in exc.output or past in exc.output):
                return _reported(solution_timeout(timeout)), True
            if not acted:
                raise VerifierError(
                    f'The verifier timed out before the agent acted: {exc}'
                ) from exc
            if started not in exc.output:
                details = f'The verifier timed out and nothing it printed came back: {exc}'
                lost = _judged_zero(
                    details, 'policy_sandbox_failure', {'failure_kind': failure_kind(exc)}
                )
                return _reported(lost), True
            raise VerifierError(
                f"The verifier timed out before it read the agent's output: {exc}"
            ) from exc
        printed, stdout = stdout, stdout.replace(past, '')
        told_past = past in printed and (exit_code != 0 or ended_twice(stdout, mark))
        read = (acted or replied) and (told_past or consulted in stdout)
        if read and not 0 <= exit_code < 128:
            details = f"The verifier was killed (exit {exit_code}) handling the agent's output"
            killed = _judged_zero(details, 'solution_error', {'verifier_exit_code': exit_code})
            return _reported(killed), True
        if sent:
            _check_alive(exit_code, self._backend.exec)
        stdout = own_verdict(stdout, mark)
        stdout = stdout.replace(consulted, '').replace(started, '')
        return VerifierOutput(exit_code, stdout, stderr), read

    def _failure(self, exc: BaseException) -> RunResult:
        """The result of an episode that *exc* ended once the agent had acted (see
        :func:`failure_result`): a failed step, a failed stop of the agent's processes, or
        a final verifier whose sandbox died or whose upload failed."""
        return failure_result(exc, self.sandbox_id, exhausted=self._ran_out_the_clock(exc))

    @property
    def _acted(self) -> bool:
        """Whether the agent has acted: a step of its is on the record. A step goes on it once
        it ran and was observed, or once it failed, which ends the episode; an action the
        environment rejects never does. The one rule, on every backend, for whether a
        failure after the steps may be the agent's doing (see :meth:`_score`)."""
        return bool(self._trajectory.steps)

    def _sent(self, *applied: Action) -> bool:
        """Whether an action of the agent's was sent to the sandbox: *applied*, the one the
        step applies, or one on the record. Every type is sent but those in
        :data:`~deepgym.models.NON_ACTING` (a wait, a screenshot, done), and an action the
        environment rejects never goes on the record. Until one is, nothing of the agent's
        reached the sandbox, so a step's failure can't be its doing (see :meth:`_charged`)."""
        return any(
            sent.action_type not in NON_ACTING
            for sent in (*applied, *(step for _, step in self._trajectory.steps))
        )

    def _charged(self, exc: BaseException) -> BaseException:
        """Return *exc*, or the agent's judged 0 for it when the agent may have caused it: a
        provider failure under an :class:`~deepgym.exceptions.AgentReachableError`, raised as
        a :class:`~deepgym.exceptions.PolicyProviderError` of its ``kind``. It is called only
        once the agent may have: in a step once an action was sent (:meth:`_sent`), the step's
        own included, or in :meth:`_score` once the agent acted (:attr:`_acted`). So the
        window with no verdict ends when the agent's first action is sent: a failure while
        the session starts, its first screenshot included, or under a first wait, screenshot
        or done, has no verdict. Nor has what the provider's own records prove (an eviction;
        see :func:`failure_result`)."""
        if (
            isinstance(exc, AgentReachableError)
            and is_infrastructure_failure(exc)
            and not provider_proven(exc)
        ):
            return PolicyProviderError(str(exc), exc.kind, infrastructure_failure_kind(exc))
        return exc

    def _ran_out_the_clock(self, exc: BaseException) -> bool:
        """Whether *exc* is a provider lifetime the agent's actions ran out (see
        :func:`ran_out_the_clock`)."""
        return ran_out_the_clock(exc, self._acting_s, time.monotonic() - self._opened)


def run_episode(
    session: Session, agent: Callable[[Observation], Action]
) -> tuple[Trajectory, RunResult]:
    """Drive *session* with *agent* until done, then score it.

    Args:
        session: A fresh, unstarted session. It is closed afterwards.
        agent: Callable mapping an observation to the next action.

    Returns:
        Tuple of (trajectory, final_result). A step that failed after its action may have
        run ends the episode, and the result is the one it fixed (see :meth:`Session.step`).
    """
    with session:
        obs = session.start()
        while not session.done:
            try:
                obs = session.step(agents_code(agent, obs)).observation
            except Exception:
                if not session.done:  # the agent failed, or its action was rejected
                    raise
        return session.trajectory, session.score()


def _remaining(deadline: float | None) -> float | None:
    if deadline is None:
        return None
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError('Step exhausted the agent wall-time budget')
    return remaining


def ran_out_the_clock(exc: BaseException, acting_s: float, elapsed_s: float) -> bool:
    """Whether *exc* is the provider retiring the sandbox at the end of its lifetime after
    the agent's own actions took at least half of the *elapsed_s* seconds (*acting_s*): then
    the agent ran the clock out (stalling with sleeps or waits, say), not the host.

    ponytail: half is a line, not a measure of fault; an agent that stalls for less needs
    the host to have spent as long (inference, say) for the lifetime to run out.
    """
    return isinstance(exc, SandboxExpiredError) and 2 * acting_s >= elapsed_s


def failure_result(exc: BaseException, sandbox_id: str, *, exhausted: bool = False) -> RunResult:
    """Return the result of an episode that *exc* ended once the agent had acted.

    The rule for sessions, shared with :mod:`deepgym.integrations.verl_tool` and Harbor's
    agent phase. Only a failure that is ours for certain has no verdict:

    * a network or provider failure, or the provider refusing our credentials (see
      :func:`~deepgym.exceptions.is_infrastructure_failure`);
    * a verifier that couldn't run (DeepGym couldn't prepare it, see :func:`_guarded`, or its
      launch failed), failed, or timed out
      before it read the agent's output (:class:`~deepgym.exceptions.VerifierError`; after,
      the verifier reports the agent's 0 itself, see :meth:`Session._verify`);
    * a grader that failed on its own, before it took the agent's files or for want of a
      command or a python3 that can check them (:class:`GraderSetupError`);
    * the provider retiring the sandbox at the end of its lifetime
      (:class:`~deepgym.exceptions.SandboxExpiredError`), unless *exhausted*: the agent's
      own actions ran the clock out (see :meth:`Session._ran_out_the_clock`);
    * an interrupt, and whatever failed after a command's (its sandboxes are deleted then).

    Anything else follows from the agent's actions (its sandbox died, its files blocked a
    harness write, a write failed on a disk it fills or a path it controls, a command that
    hung): a judged 0 (``policy_sandbox_failure``), or breaking the sandbox would dodge the
    score. So is a failure the rule can't read. A failure that names its own judged 0 keeps
    that name (a :class:`~deepgym.exceptions.PolicyProviderError`). A lifetime the agent ran
    out (*exhausted*) cut its run short, so that 0 is marked ``truncated``. Each such 0 names
    the error in ``metrics['failure_kind']``: the rule may have read one of ours as the agent's.
    """
    if not isinstance(exc, Exception):
        return error_result(exc, sandbox_id)
    try:
        open_now.check_not_interrupted()
    except SandboxError as interrupted:
        return error_result(interrupted, sandbox_id)
    try:
        ours = isinstance(exc, VerifierError | SandboxExpiredError) and not exhausted
        ours = ours or isinstance(exc, GraderSetupError) or is_infrastructure_failure(exc)
        result = error_result(exc, sandbox_id)
    except Exception:  # an exception that breaks the rule is never a reason to mask it
        ours = False
        result = error_result(SandboxError(type(exc).__name__), sandbox_id)
    if ours:
        return result
    kind = result.error_type if result.has_verdict else 'policy_sandbox_failure'
    metrics = {'failure_kind': failure_kind(exc)}
    judged = {'error_type': kind, 'truncated': exhausted, 'metrics': metrics}
    return result.model_copy(update=judged)


def _fits_command_line(command: str) -> bool:
    """Whether *command* can go on a command line, whichever provider quotes it: it is short
    enough, and has no null byte and no half of a character (a lone surrogate)."""
    if re.search('[\0\ud800-\udfff]', command):
        return False
    # A command is quoted three times at most (by Daytona), which makes 53 characters of each '.
    return len(command.encode()) + 52 * command.count("'") <= _MAX_COMMAND_LINE


def _tells(note: str, folder: object) -> str:
    """Shell that prints the *note* for the agent on its work directory, *folder*."""
    return f'printf {shlex.quote(note)} {shlex.quote(str(folder))}'


def _joined(output: VerifierOutput) -> ExecResult:
    """Return a command's *output* as one text: stdout, then stderr."""
    exit_code, stdout, stderr = output
    return ExecResult(exit_code, stdout + ('\n' + stderr if stderr else ''))


def _until_stopped(printed: str) -> str:
    """Return what a stopped command had *printed*, up to the end of a line: it may be all that the
    agent learns of it. Of more than :data:`_MOST_OF_A_STOPPED` the middle is left out, cut between
    two lines if it has any."""

    def line(text: str) -> str:
        return text if not text or text.endswith('\n') else f'{text}\n'

    if len(printed) > _MOST_OF_A_STOPPED:
        half = _MOST_OF_A_STOPPED // 2
        start, end = printed[:half], printed[-half:]
        start = start[: start.rfind('\n') + 1] or start
        end = end[end.find('\n') + 1 :] or end
        left_out = len(printed) - len(start) - len(end)
        printed = f'{line(start)}[{left_out} characters are left out here]\n{end}'
    return line(printed)


def _check_alive(exit_code: int, run: Callable[[str, int], object]) -> None:
    """If a command's *exit_code* says that it was killed, *run* one that does nothing, which a
    sandbox that is gone refuses. One that gives no answer proves nothing: the provider may be why.

    Raises:
        SandboxDiedError: If the sandbox is gone.
    """
    if exit_code != _KILLED:
        return
    try:
        run('true', 30)
    except SandboxDiedError:
        raise
    except Exception:
        return


def _checked(what: str, result: ExecResult) -> str:
    """Return *result*'s output, or raise if the command failed."""
    if result.exit_code != 0:
        raise SandboxError(f'{what} exited {result.exit_code}: {result.output}')
    return result.output


# Puts deepgym_solution on a session verifier's path where the backend ships it.
_RUNTIME_ON_PATH = """\
import os as _dg_os
import sys as _dg_sys

if 'DEEPGYM_RUNTIME' in _dg_os.environ:
    _dg_sys.path.insert(0, _dg_os.path.dirname(_dg_os.environ['DEEPGYM_RUNTIME']))
"""


def _guarded(code: str, mark: str) -> str:
    """Return session verifier *code* with deepgym_solution on its path and *mark* as its
    DEEPGYM_CONSULTED, exiting 2 on a crash (see
    :func:`~deepgym.verifier_template.guard_crashes`) so it never counts as a failed run.

    The mark goes in the code, which only the verifier user reads, not in a variable on a
    command line any process in the sandbox can list.

    Raises:
        VerifierError: If that fails. Only the environment's code and the mark go in, so it is
            never the agent's doing: no verdict. What the agent printed can fill our memory,
            though, so a MemoryError is raised as it is.
    """
    prelude = (
        f'{_RUNTIME_ON_PATH}'
        f'_dg_told["DEEPGYM_CONSULTED"] = _dg_os.environ["DEEPGYM_CONSULTED"] = {mark!r}\n'
        f'_dg_os.write(1, b"\\n{mark}:start\\n")\n'
    )
    try:
        return guard_crashes(code, prelude)
    except MemoryError:
        raise
    except Exception as exc:
        said = f'{type(exc).__name__}: {error_text(exc)}'
        raise VerifierError(f'Could not prepare the verifier: {said}') from exc


def _call_limit(code: str) -> dict[str, str]:
    """The limit for a call that a single-answer gym brings into a session in its verifier's *code*
    (see :mod:`deepgym.session_env`). The verifier is told it from the start, as in a single run."""
    line = r'^_dg_os\.environ\["DEEPGYM_CASE_TIMEOUT"\] = \'(.+)\'$'
    limit = re.search(line, code, re.MULTILINE)
    return {'DEEPGYM_CASE_TIMEOUT': limit[1]} if limit else {}


def _launch_failed(stdout: str) -> bool:
    """Whether a verifier's last protocol line reports that the agent's code couldn't be
    launched (the crash guard's ``sandbox_error``): the machine's failure, even after the
    verifier read the agent's output."""
    try:
        report = read_json(_extract_json_line(stdout) or 'null')
    except ValueError:
        return False
    return isinstance(report, dict) and report.get('error_type') == 'sandbox_error'


def _failed_after_reading(
    exc: BaseException, elapsed_ms: float, sandbox_id: str, stderr: str
) -> RunResult:
    """Return the judged 0 of a verifier that failed after reading the agent's output."""
    details = f'{FAILED_AFTER_READING}: {exc}'
    verdict = _judged_zero(details, 'solution_error').verifier_result
    return build_run_result(verdict, elapsed_ms, sandbox_id, stderr=stderr, exit_code=1)


def _unsettled_result(why: str, writes: Sequence[JsonValue], sandbox_id: str) -> RunResult:
    """Return the result of an episode whose tool *writes* the app may still apply: no
    verdict, whatever the score would be, since any write could still raise or lower it. A
    policy that learns to leave writes unsettled shows in the masked rate (see
    :mod:`deepgym.integrations.reward`)."""
    listed = json.dumps(writes, ensure_ascii=False)
    return RunResult(
        score=0.0,
        passed=False,
        output=f'Not graded, tool writes unsettled ({why}): {listed}',
        stderr='',
        exit_code=1,
        execution_time_ms=0.0,
        sandbox_id=sandbox_id,
        error_type='unsettled_write',
    )


def _never_sent(output: str) -> bool:
    """Whether a tool runner's record shows its request never reached the app."""
    try:
        return read_json(output).get('uncertain') is False
    except (ValueError, AttributeError):
        return False


def _reported(executed: ExecutionResult) -> VerifierOutput:
    """Return *executed*, a judged 0, as the verifier would have printed it."""
    return VerifierOutput(executed.exit_code, executed.verifier_result.model_dump_json(), '')


@contextmanager
def _entering(folder: Path) -> Iterator[None]:
    """Raise a :class:`VerifierUploadError` if *folder* can't be made or entered."""
    try:
        yield
    except OSError as exc:
        if str(exc.filename) != str(folder):  # bash does not start, say
            raise
        raise VerifierUploadError(f'{_NO_FOLDER}: {exc}') from exc


@contextmanager
def _nameless_file(content: bytes) -> Iterator[int]:
    """Open a file that holds *content*, for a program that gets it by its number.

    A command line is too short for a long verifier (on Linux an argument has 128 KB at most), and
    a file with a name is one that the agent's processes could swap.
    """
    import fcntl  # Unix only, like the local sandboxes

    with tempfile.TemporaryFile() as file:
        file.write(content)
        file.seek(0)
        # Above the standard files' numbers, in case this process has closed its own.
        fd = fcntl.fcntl(file, fcntl.F_DUPFD_CLOEXEC, 3)
    try:
        yield fd
    finally:
        os.close(fd)


def _signals_done(output: str) -> bool:
    """Return True if output has a line 'DONE' or a JSON line with "done": true."""
    for line in output.splitlines():
        stripped = line.strip()
        if stripped == 'DONE':
            return True
        if stripped.startswith('{') and stripped.endswith('}'):
            try:
                if read_json(stripped).get('done') is True:
                    return True
            except (ValueError, AttributeError):
                continue
    return False
