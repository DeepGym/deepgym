"""Docker: one container per sandbox, started with ``--network none`` so it has
loopback only. Needs a running Docker daemon (Docker Desktop, OrbStack, colima, ...).

Containers share the Docker host's kernel, so this is weaker isolation than the
VM-based providers (Apple container, E2B, Daytona). A process limit and
no-new-privileges keep a fork bomb or a setuid binary from reaching past the
container.
"""

from __future__ import annotations

import contextlib
import json
import shlex
import subprocess
import time

from deepgym.exceptions import SandboxError, SandboxUnreachableError
from deepgym.process_groups import looks_cut_off
from deepgym.sandboxes.cli import _START_TIMEOUT_S, CliContainer, RunningSandbox
from deepgym.sandboxes.protocol import SandboxImage

_ENDING_S = 0.5
"""How long Docker gets to notice that a container has ended."""
_NETWORK_S = 5
"""How long Docker gets to say when it made its default network."""
_MADE = (
    '{{if index .Options "com.docker.network.bridge.default_bridge"}}{{.Created.UnixNano}}{{end}}'
)
"""That time. Podman has no such option: it makes its own default network anew while its containers
live on."""
_AHEAD_S = 60
"""How far Docker's clock may be ahead of this machine's, in a virtual machine or on another one."""
_ENTRYPOINT = (
    "Its main program was the image's ENTRYPOINT, %s, started with the arguments sleep infinity. "
    'When that program ends, the container stops. If the task does not need it, the line '
    'ENTRYPOINT [] in a Dockerfile turns it off.'
)
_COLLECTS = ('/bin/sh', '-c', 'sleep infinity; exec sleep infinity')
"""Waits too, and collects the ended processes that lost their parent, which count among the 512
until the main program does: a shell does while it waits for its sleep, a sleep alone never. If a
program ends that sleep, the shell becomes one, and the container goes on."""


def _cut_off(failed: subprocess.CompletedProcess) -> bool:
    """Whether a command may have *failed* because its container was ending: it was killed before
    it said anything, such as a verdict, or it never started. Docker writes why it could not start
    one to stdout, with a carriage return."""
    killed = failed.returncode == 137 and not failed.stdout + failed.stderr
    return killed or failed.stdout.endswith(b'\r\n')


class DockerContainer(CliContainer):
    """A running Docker container with no network."""

    cli = 'docker'
    install = (
        'Docker is not installed, or `docker` is not on your PATH. '
        'Get it from https://docs.docker.com/get-started/get-docker/'
    )
    start = 'Docker does not answer. Start it (`docker info` says what is wrong).'
    run_flags = ('--network', 'none', '--pids-limit', '512', '--security-opt', 'no-new-privileges')
    # --volumes: a folder that the image declares as a volume, such as a database's, goes too.
    delete_args = ('rm', '--force', '--volumes')
    list_args = ('ps', '--filter', 'label=deepgym=1', '--format', '{{json .}}')
    network_blocked = True

    def __init__(self, image: str | None = None) -> None:
        super().__init__(image)
        # Not before the start, which may be what brings Docker up.
        self._started = time.time_ns()

    def _start(self) -> subprocess.CompletedProcess:
        try:
            self._choose_what_waits()
        except SandboxError:  # Most often because the image is not pulled yet.
            try:
                pull = ('pull', '--quiet', self.image)
                pulled = self._cli(*pull, timeout=_START_TIMEOUT_S, interruptible=True)
            except subprocess.TimeoutExpired as exc:
                raise SandboxError(f'Container did not start within {_START_TIMEOUT_S}s') from exc
            if looks_cut_off(pulled.returncode, pulled.stderr.decode('utf-8', 'replace')):
                return pulled
            with contextlib.suppress(SandboxError):  # The start says why there is no image.
                self._choose_what_waits()
        return super()._start()

    def _choose_what_waits(self) -> None:
        """Have the container wait with :data:`_COLLECTS` if the image has no ENTRYPOINT. One that
        has gets ``sleep infinity`` as its arguments, for it may take no others. So does one whose
        ENTRYPOINT can't be read.

        Not with Docker's ``--init``: a host can lack the program for it, and then nothing starts.

        Raises:
            SandboxError: If the image is not here, or Docker does not answer.
        """
        with contextlib.suppress(subprocess.TimeoutExpired, ValueError):
            if not self._entrypoint():
                self.waits = _COLLECTS

    def _entrypoint(self) -> list[str] | None:
        """The image's ENTRYPOINT.

        Raises:
            SandboxError: If the image is not here, or Docker does not answer.
            ValueError: If the answer can't be read.
        """
        look = ('image', 'inspect', '--format', '{{json .Config.Entrypoint}}', self.image)
        return json.loads(self._answer(*look))

    def _inspect_image(self) -> SandboxImage:
        """Read the registry digest of the image the container was created from.

        Docker keeps one per repository the image came through; an image built here has none.
        """
        image_id = self._answer('inspect', '--format', '{{.Image}}', self.id).strip()
        listed = self._answer('image', 'inspect', '--format', '{{json .RepoDigests}}', image_id)
        digests = sorted({entry.partition('@')[2] for entry in json.loads(listed) or ()})
        if len(digests) == 1:
            return SandboxImage(self.image, digests[0], None)
        if digests:
            reason = f'image {image_id} has several registry digests: {", ".join(digests)}'
        else:
            reason = f'image {image_id} has no registry digest (built locally, or never pulled)'
        return SandboxImage(self.image, None, reason)

    def _gone(self, failed: subprocess.CompletedProcess | None = None) -> bool:
        """Also whether it is about to be: Docker lists a container until it has cleared up its
        files, which can take longer than :data:`_ENDING_S`.

        Raises:
            SandboxUnreachableError: Also if Docker was restarted, which ends its containers.
        """
        until = time.monotonic() + (_ENDING_S if failed and _cut_off(failed) else 0)
        while time.monotonic() < until and self._runs():
            time.sleep(0.05)
        gone = super()._gone(failed)
        if gone and self._restarted():
            raise SandboxUnreachableError(
                f'Docker was restarted, which stopped container {self.id}.'
            )
        return gone

    def _restarted(self) -> bool:
        """Whether Docker was started after this container. It doesn't say when that was, but each
        start makes its default network anew, unless containers live on. If the look fails, the
        answer is no. So it is if that time is still far off: then this machine's clock was set
        back after Docker's start."""
        look = ('network', 'inspect', '--format', _MADE, 'bridge')
        try:
            made = int(self._cli(*look, timeout=_NETWORK_S).stdout)
        except Exception:
            return False
        return self._started < made < time.time_ns() + _AHEAD_S * 10**9

    def _stopped(self) -> bool:
        """Not by the listing alone, which has a container until it is cleared up."""
        return not self._runs() and super()._stopped()

    def _runs(self) -> bool:
        """Whether the container runs. While Docker clears it up, the answer waits for that."""
        look = ('container', 'inspect', '--format', '{{.State.Running}}', self.id)
        try:
            return self._answer(*look).strip() == 'true'
        except (SandboxError, subprocess.TimeoutExpired):
            return False  # It is gone. If Docker can't tell, its listing says so.

    def _main_program(self) -> str:
        """The image's ENTRYPOINT, if it has one. Only one that keeps running, or starts the command
        it gets, keeps the container alive."""
        try:
            program = self._entrypoint()
            return _ENTRYPOINT % shlex.join(program) if program else ''
        except Exception:  # only words are lost
            return ''

    @staticmethod
    def _parse_listing(output: str) -> list[RunningSandbox]:
        """Parse ``docker ps --format '{{json .}}'``: one JSON object per line."""
        rows = [json.loads(line) for line in output.splitlines() if line.strip()]
        return [
            RunningSandbox(
                id=row['Names'], image=row['Image'], state=row['State'], started=row['CreatedAt']
            )
            for row in rows
        ]
