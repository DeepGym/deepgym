"""Container CLIs (Apple ``container``, ``docker``) as sandboxes.

Each sandbox is one detached container whose main program only waits. Commands go through
``<cli> exec`` and files through its stdin. The two CLIs take the same flags for
everything used here, so a provider only names its CLI and how it differs.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import logging
import os
import re
import shutil
import signal
import subprocess
import tarfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import ClassVar
from uuid import uuid4

from pydantic import BaseModel, ConfigDict

from deepgym.error_text import error_text
from deepgym.exceptions import (
    ProviderUnavailableError,
    SandboxDiedError,
    SandboxError,
    SandboxUnreachableError,
)
from deepgym.process_groups import (
    CUT_OFF_EXITS,
    INTERRUPTED,
    looks_cut_off,
    was_stopped,
    watcher_if_any,
)
from deepgym.sandboxes import open_now
from deepgym.sandboxes.protocol import (
    STDERR_MARK,
    TIMEOUT_EXIT_CODES,
    TRUSTED_PATH,
    ExecResult,
    SandboxImage,
    SandboxTimeoutError,
)
from deepgym.sandboxes.registry import is_public
from deepgym.sandboxes.uploads import File

logger = logging.getLogger(__name__)

DEFAULT_IMAGE = os.environ.get('DEEPGYM_CONTAINER_IMAGE') or 'python:3.12-slim'
_TOO_MANY_CPUS = re.compile(r'range of CPUs is from [\d.]+ to ([\d.]+)', re.IGNORECASE)
"""How Docker refuses more CPUs than its machine has, up to 26 with a capital letter. The group is
how many it has."""
_START_TIMEOUT_S = 300
_UPLOAD_TIMEOUT_S = 120
_LATE_S = 0.5
"""How long after a start was cut off to look for its container again. The daemon goes on for a
moment: with Docker, ten at once were there 0.06 s after their CLIs had ended."""
_BUILD_TIMEOUT_S = 1800
_NO_REGISTRY = re.compile(
    # Docker's words, which are Go's
    r'dial tcp|proxyconnect|i/o timeout|TLS handshake timeout|Client\.Timeout exceeded'
    r'|context deadline exceeded|connection reset by peer|": EOF'
    # Apple's, which are Swift's
    r'|NIOConnectionError|HTTPClientError\.\w*(?:[Tt]imeout|[Cc]losed)|repository hostname'
    # A server error of the registry's own
    r'|(?:unexpected (?:HTTP )?status|failed with response)\b[^\n]*: 5\d\d\b'
)
"""How the CLIs say that an image's registry does not answer, or not as one."""
_NOT_ALLOWED = b'permission denied while trying to connect'
"""How Docker's CLI says that this user may not open its daemon's socket."""
_BEING_REMOVED = 'is already in progress'
"""How Docker refuses to remove a container while an earlier request for that is at work."""
_ERROR = re.compile(r'^(?:docker|Error): .*', re.MULTILINE | re.DOTALL)
"""A CLI's error, after what it prints while it pulls an image."""
_NAME_PREFIX = 'deepgym-'


def context_digest(context: Path) -> str:
    """Hash build inputs including paths, permissions, file contents and link targets."""
    digest = hashlib.sha256()
    for path in sorted(context.rglob('*')):
        mode = path.lstat().st_mode
        if path.is_symlink():
            data = os.readlink(path).encode()
        elif path.is_file():
            data = path.read_bytes()
        else:
            data = b''
        digest.update(f'{path.relative_to(context).as_posix()}\0{mode:o}\0{len(data)}\0'.encode())
        digest.update(data)
    return digest.hexdigest()


def _env_flags(env: Mapping[str, str]) -> list[str]:
    """*env* as a container CLI's options."""
    return [part for name, value in env.items() for part in ('--env', f'{name}={value}')]


class RunningSandbox(BaseModel):
    """A live DeepGym container as its CLI lists it."""

    model_config = ConfigDict(frozen=True)

    id: str
    image: str
    state: str
    started: str


class CliContainer:
    """A running container, deleted by :meth:`delete`."""

    cli: ClassVar[str]
    install: ClassVar[str]
    start: ClassVar[str]
    """What to do about a CLI that is not here, and about a daemon or service that is silent."""
    status_args: ClassVar[tuple[str, ...]] = ('info',)
    # Caps per sandbox, so hostile code can't starve the machine running the containers. The first
    # start on a machine with fewer CPUs lowers theirs.
    cpus: ClassVar[str] = '2'
    memory: ClassVar[str] = '2g'
    run_flags: ClassVar[tuple[str, ...]] = ()
    delete_args: ClassVar[tuple[str, ...]]
    list_args: ClassVar[tuple[str, ...]]
    network_blocked: ClassVar[bool]
    waits: tuple[str, ...] = ('sleep', 'infinity')
    """The command that keeps the container running."""
    lifetime_s = None
    cleared: Mapping[str, str] = {}

    def __init__(self, image: str | None = None) -> None:
        self.id = f'{_NAME_PREFIX}{uuid4().hex[:12]}'
        self.image = image or DEFAULT_IMAGE
        if self.image.startswith('-'):
            raise SandboxError('Container image names cannot start with a dash')
        started = self._start()
        if few := _TOO_MANY_CPUS.search(started.stderr.decode()):
            asked, cpus = self.cpus, f'{float(few[1]):g}'
            type(self).cpus = cpus
            if asked != cpus:  # Another sandbox may have started meanwhile and found it out.
                logger.warning(
                    '%s has %s CPU, so each sandbox gets %s in place of %s.',
                    self.cli,
                    cpus,
                    cpus,
                    asked,
                )
            started = self._start()
        if started.returncode != 0:
            said = started.stderr.decode()
            if error := _ERROR.search(said):
                said = error[0]
            # A registry that the environment alone names is its own matter, a mistyped one too.
            down = _NO_REGISTRY.search(said) and is_public(self.image)
            kind = ProviderUnavailableError if down else SandboxError
            raise kind(f'Failed to start container: {said}')

    def _start(self) -> subprocess.CompletedProcess:
        try:
            started = self._cli(
                'run', '--detach', '--rm', '--name', self.id, '--label', 'deepgym=1',
                '--cpus', self.cpus, '--memory', self.memory, *self.run_flags,
                self.image, *self.waits,
                timeout=_START_TIMEOUT_S, interruptible=True,
            )  # fmt: skip
        except subprocess.TimeoutExpired as exc:
            self._delete_cut_off()
            raise SandboxError(f'Container did not start within {_START_TIMEOUT_S}s') from exc
        except KeyboardInterrupt:
            self._delete_cut_off()
            raise
        if looks_cut_off(started.returncode, started.stderr.decode('utf-8', 'replace')):
            self._delete_cut_off()
        return started

    def _delete_cut_off(self) -> None:
        """Delete the container of a CLI that was cut off: it may come up all the same."""
        self.delete()
        time.sleep(_LATE_S)
        self.delete()

    @classmethod
    def build(cls, context: Path) -> str:
        """Build the Dockerfile in *context*, unless an identical build exists; return its tag.

        The tag hashes every path in *context* with its permission bits, and each file's
        bytes or each link's target, so changing any of them means a new build.

        Raises:
            SandboxError: If the build fails or times out.
        """
        tag = f'{_NAME_PREFIX}build:{context_digest(context)[:16]}'
        if cls._cli('image', 'inspect', tag, timeout=30).returncode == 0:
            return tag
        try:
            built = cls._cli(
                'build', '--tag', tag, str(context), timeout=_BUILD_TIMEOUT_S, interruptible=True
            )
        except subprocess.TimeoutExpired as exc:
            raise SandboxError(f'Building {context} took over {_BUILD_TIMEOUT_S}s') from exc
        if built.returncode != 0:
            raise SandboxError(f'Failed to build {context}: {built.stderr.decode()}')
        return tag

    @classmethod
    def problem(cls) -> str:
        """Why no container can start on this machine and what to do about it, or '' if the CLI is
        installed and its daemon or service answers."""
        if shutil.which(cls.cli) is None:
            return cls.install
        said = b''
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            asked = subprocess.run(
                [cls.cli, *cls.status_args],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=15,
            )
            if asked.returncode == 0:
                return ''
            said = asked.stdout
        if _NOT_ALLOWED in said:
            return (
                'Your user may not use Docker. '
                'https://docs.docker.com/engine/install/linux-postinstall/ says how to change that.'
            )
        return cls.start

    def exec(
        self,
        command: str,
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout: int | None = None,
    ) -> ExecResult:
        """Run *command* with sh in the container; output is stdout followed by stderr.

        A CLI that gives no answer, or a failed exec, is the daemon's failure only if the
        daemon can't list containers either: anything else, even an exec that couldn't
        start, may come from what ran in the container before (processes or memory it
        used up), so it stays the command's outcome.

        Raises:
            SandboxTimeoutError: If the command outruns *timeout* seconds.
            SandboxDiedError: If the container stopped during the command.
            SandboxUnreachableError: If the CLI gave no answer or the exec failed, and the
                daemon can't list containers. Or if a stop of everything has ended the CLI.
        """
        argv = ['exec']
        if cwd:
            argv += ['--workdir', cwd]
        argv += [*_env_flags(env or {}), self.id]
        if timeout:
            argv += ['/usr/bin/timeout', '--kill-after=2', str(timeout)]
        argv += ['/bin/sh', '-c', command]
        mark = re.search(rf'{STDERR_MARK}\w+', command)
        last = mark[0].encode() if mark else b''
        start = time.monotonic()
        try:
            done = self._cli(*argv, timeout=(timeout or 3600) + 15, last=last)
        except subprocess.TimeoutExpired as exc:
            printed = ((exc.stdout or b'') + (exc.stderr or b'')).decode('utf-8', 'replace')
            if self._gone():
                raise SandboxDiedError(f'Container {self.id} stopped', printed) from exc
            raise SandboxTimeoutError(f'command exceeded {timeout}s', printed) from exc
        output = done.stdout.decode('utf-8', 'replace') + done.stderr.decode('utf-8', 'replace')
        if timeout and done.returncode in TIMEOUT_EXIT_CODES:
            if time.monotonic() - start >= timeout:
                raise SandboxTimeoutError(f'command exceeded {timeout}s', output)
        # A failed exec may mean the container itself is gone; only the listing can tell.
        if done.returncode != 0 and self._gone(done):
            raise self._died(output)
        return ExecResult(done.returncode, output)

    def _gone(self, failed: subprocess.CompletedProcess | None = None) -> bool:
        """Whether the container no longer runs, after a command in it that *failed* or gave no
        answer.

        Raises:
            SandboxUnreachableError: If the CLI can't list containers, so what it reported
                about the command can't be trusted either.
        """
        try:
            return all(box.id != self.id for box in self.running())
        except SandboxError as exc:
            raise SandboxUnreachableError(f'{self.cli} cannot list containers: {exc}') from exc

    def check_runs(self) -> None:
        """For right before the agent's first action: until then, the container's end is no doing
        of the agent's. A look that fails or can't be read proves nothing, and the action goes on.

        Raises:
            SandboxUnreachableError: If the container has stopped.
        """
        try:
            if not self._stopped():
                return
        except Exception:
            return
        said = f'Container {self.id} stopped before the agent did anything.'
        raise SandboxUnreachableError(f'{said} {self._main_program()}'.rstrip())

    def _stopped(self) -> bool:
        """Whether the container has stopped, asked between two commands."""
        return self._gone()

    def _died(self, printed: str) -> SandboxDiedError:
        """The error of a command whose container stopped, after it had *printed* so much. What
        the image has to do with it is on the first line: many places show no other."""
        why = self._main_program()
        said = '\n'.join(filter(None, (why, printed.strip())))
        return SandboxDiedError(f'Container {self.id} stopped{"." if why else ":"} {said}', printed)

    def _main_program(self) -> str:
        """Why the image itself may be what stopped its container, or '' if it can't be told."""
        return ''

    def booted_image(self) -> SandboxImage:
        """Return the image the container runs and its digest, as the CLI reports them.

        A failed lookup is the reason there is no digest, never an error.
        """
        try:
            return self._inspect_image()
        except (SandboxError, subprocess.TimeoutExpired, ValueError, LookupError, TypeError) as exc:
            return SandboxImage(self.image, None, f'could not inspect container {self.id}: {exc}')

    def _inspect_image(self) -> SandboxImage:
        """Ask the CLI which image the container runs.

        Raises:
            SandboxError: If the CLI fails.
            ValueError, LookupError, TypeError: If its answer isn't shaped as expected.
        """
        raise NotImplementedError

    @classmethod
    def _answer(cls, *args: str) -> str:
        """Return the stdout of ``<cli> <args>``.

        Raises:
            SandboxError: If the command fails.
        """
        done = cls._cli(*args, timeout=30)
        if done.returncode != 0:
            raise SandboxError(done.stderr.decode('utf-8', 'replace').strip())
        return done.stdout.decode('utf-8', 'replace')

    def upload(self, content: bytes, path: str) -> None:
        """Write *content* to *path* inside the container, creating parent directories.

        Raises:
            SandboxDiedError: If the container has stopped.
            SandboxUnreachableError: If a stop of everything has ended the CLI.
            SandboxError: If the write fails any other way.
        """
        # Empty content goes without stdin: an exec --interactive handed no input at all can
        # leave `cat` waiting for an end of input that never comes (seen with Docker).
        if content:
            stdin, write = ('--interactive',), 'cat > "$1"'
        else:
            stdin, write = (), ': > "$1"'
        script = f'PATH={TRUSTED_PATH}; mkdir -p "$(dirname "$1")" && {write}'
        try:
            done = self._cli(
                'exec', *stdin, '--workdir', '/', *_env_flags(self.cleared), self.id,
                '/bin/sh', '-c', script, 'upload', path, input=content, timeout=_UPLOAD_TIMEOUT_S,
            )  # fmt: skip
        except subprocess.TimeoutExpired as exc:
            if self._gone():
                raise SandboxDiedError(f'Container {self.id} stopped uploading {path}') from exc
            raise SandboxError(f'Upload of {path} timed out') from exc
        if done.returncode != 0:
            said = (done.stdout + done.stderr).decode('utf-8', 'replace')
            if self._gone(done):
                raise self._died(said)
            raise SandboxError(f'Failed to upload {path}: {said}')

    def upload_together(self, files: Sequence[File]) -> bool:
        """Write *files* with one ``tar`` in the container, which not every image has. Return
        whether that worked. It does not if one of them is there already: tar would put a new file
        in its place, and :meth:`upload` writes into the old one, or through it if it is a link.

        Raises:
            SandboxUnreachableError: If a stop of everything has ended the CLI.
        """
        packed = io.BytesIO()
        # In GNU's format, which every tar reads.
        with tarfile.open(fileobj=packed, mode='w', format=tarfile.GNU_FORMAT) as tar:
            for content, path in files:
                entry = tarfile.TarInfo(path.lstrip('/'))
                entry.size = len(content)
                tar.addfile(entry, io.BytesIO(content))
        # -m: as new as any file that is written now. -o: with the group that its folder gives it.
        # An image can have options of its own for tar, or a tar with some built in, and some leave
        # files out without a word.
        script = (
            f'PATH={TRUSTED_PATH}; for path do [ ! -e "$path" ] && [ ! -L "$path" ] || exit; done; '
            'TAR_OPTIONS= tar -xomf - -C / || exit; for path do [ -f "$path" ] || exit; done; '
            'echo "$path"'
        )
        try:
            done = self._cli(
                'exec', '--interactive', '--workdir', '/', *_env_flags(self.cleared), self.id,
                '/bin/sh', '-c', script, 'upload', *(path for _, path in files),
                input=packed.getvalue(), timeout=_UPLOAD_TIMEOUT_S, last=path.encode(),
            )  # fmt: skip
        except (OSError, subprocess.TimeoutExpired):  # OSError: too many names for the host
            return False
        return path.encode() in done.stdout

    def delete(self) -> bool:
        """Stop and remove the container; never raises, and a failure is logged.

        Returns:
            False if removing it failed and it still runs, or the CLI can't list containers.
        """
        try:
            self.remove(self.id)
        except SandboxError as exc:
            if _BEING_REMOVED in str(exc):  # After Ctrl-C its run and the pool both ask for it.
                open_now.discard(self)
                return True
            with contextlib.suppress(SandboxError):
                if all(box.id != self.id for box in self.running()):
                    open_now.discard(self)
                    return True  # Gone already: --rm, or killed from the console.
            logger.warning('Failed to remove container %s: %s', self.id, error_text(exc))
            return False
        open_now.discard(self)
        return True

    @classmethod
    def remove(cls, name: str) -> None:
        """Force-remove the container *name*, whoever started it.

        Raises:
            SandboxError: If the CLI is missing or the removal fails.
        """
        try:
            done = cls._cli(*cls.delete_args, name, timeout=60)
        except subprocess.TimeoutExpired as exc:
            raise SandboxError(f'Removing {name} timed out') from exc
        if done.returncode != 0:
            raise SandboxError(f'Failed to remove {name}: {done.stderr.decode().strip()}')

    @classmethod
    def running(cls) -> list[RunningSandbox]:
        """List live DeepGym containers (named ``deepgym-...``).

        Raises:
            SandboxError: If the CLI is missing or can't list containers.
        """
        try:
            done = cls._cli(*cls.list_args, timeout=30)
        except subprocess.TimeoutExpired as exc:
            raise SandboxError(f'{cls.cli} did not list containers within 30s') from exc
        if done.returncode != 0:
            detail = done.stderr.decode().strip()
            raise SandboxError(f'{cls.cli} could not list containers: {detail}')
        listed = cls._parse_listing(done.stdout.decode())
        return [box for box in listed if box.id.startswith(_NAME_PREFIX)]

    @staticmethod
    def _parse_listing(output: str) -> list[RunningSandbox]:
        """Parse the output of ``<cli> <list_args>``."""
        raise NotImplementedError

    @classmethod
    def _cli(
        cls,
        *args: str,
        input: bytes | None = None,
        timeout: float,
        interruptible: bool = False,
        last: bytes = b'',
    ) -> subprocess.CompletedProcess:
        """Run the CLI. A terminal's Ctrl-C goes to every program of a command, but to this one only
        if it is *interruptible*: one that may pull an image for minutes is. What grades an answer
        is not, or its end would count as the answer's doing.

        A stop of everything ends it all the same, and Docker's can exit with 0 then and say
        nothing. So *last* is what a command in the container prints at its end: one that did was
        not cut off. One that was may have done something already, so that is an error. Anything
        else is run again, and so is a command in the container if a Ctrl-C came before the CLI had
        a session of its own.

        Raises:
            SandboxUnreachableError: If a stop of everything has cut off a command in the container.
            SandboxError: If the CLI is missing.
        """
        in_box = args[0] == 'exec'
        ends = (-signal.SIGINT,) if in_box else CUT_OFF_EXITS
        while True:
            witness = None if interruptible else watcher_if_any()
            try:
                done = subprocess.run(
                    [cls.cli, *args],
                    input=input,
                    capture_output=True,
                    timeout=timeout,
                    check=False,
                    start_new_session=not interruptible,
                )
            except FileNotFoundError as exc:
                raise SandboxError(f'{cls.cli} CLI not found') from exc
            if done.returncode in ends and not interruptible:
                # SIGINT to everything ends Docker's up to version 26 like this, in mid-work. After
                # a real Ctrl-C it takes a second to rule that out.
                if in_box and witness and was_stopped(witness, wait=True):
                    raise SandboxUnreachableError(INTERRUPTED)
                continue
            if done.returncode:
                cut_off = looks_cut_off(done.returncode, done.stderr.decode('utf-8', 'replace'))
            elif last and last in done.stdout:
                return done
            else:
                cut_off = bool(last)
            if not witness or not was_stopped(witness, wait=cut_off):
                return done
            if in_box:
                raise SandboxUnreachableError(INTERRUPTED)
