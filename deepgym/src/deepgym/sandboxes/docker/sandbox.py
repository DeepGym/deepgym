"""Docker: one container per sandbox, started with ``--network none`` so it has
loopback only. Needs a running Docker daemon (Docker Desktop, OrbStack, colima, ...).

Containers share the Docker host's kernel, so this is weaker isolation than the
VM-based providers (Apple container, E2B, Daytona). A process limit and
no-new-privileges keep a fork bomb or a setuid binary from reaching past the
container.
"""

from __future__ import annotations

import json
import shlex
import subprocess
import time

from deepgym.exceptions import SandboxError
from deepgym.sandboxes.cli import CliContainer, RunningSandbox
from deepgym.sandboxes.protocol import SandboxImage

_ENDING_S = 0.5
"""How long Docker gets to notice that a container has ended."""
_ENTRYPOINT = (
    "Its main program was the image's ENTRYPOINT, %s, started with the arguments sleep infinity. "
    'When that program ends, the container stops. If the task does not need it, the line '
    'ENTRYPOINT [] in a Dockerfile turns it off.'
)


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
        files, which can take longer than :data:`_ENDING_S`."""
        until = time.monotonic() + (_ENDING_S if failed and _cut_off(failed) else 0)
        while time.monotonic() < until and self._runs():
            time.sleep(0.05)
        return super()._gone(failed)

    def check_runs(self) -> None:
        """Not by the listing alone, which has a container until it is cleared up."""
        if not self._runs():
            super().check_runs()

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
        look = ('image', 'inspect', '--format', '{{json .Config.Entrypoint}}', self.image)
        try:
            program = json.loads(self._answer(*look))
        except (SandboxError, subprocess.TimeoutExpired, ValueError):
            return ''
        return _ENTRYPOINT % shlex.join(program) if program else ''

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
