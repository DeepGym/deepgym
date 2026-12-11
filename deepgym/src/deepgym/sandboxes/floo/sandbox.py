"""Floo Sandboxes (extra ``floo``): isolated micro-VMs on Floo's cloud, created with
``block_network=True`` so Floo itself stops all egress, or with a domain allowlist of the
hosts a CLI agent's model provider is reached at. Needs FLOO_API_KEY (and FLOO_ORG_ID for
a person's key, to name the org the sandboxes are made in).

The ``floo-sandbox`` SDK mirrors Modal's Sandbox API, so this provider follows the Modal
one. Unlike Modal, a Floo sandbox needs no ``sleep infinity`` command to stay alive: its
files live in a workspace and a micro-VM attaches while a command runs, so it is created
with no command and lives until its timeout or :meth:`FlooSandbox.delete`.
"""

from __future__ import annotations

import logging
import posixpath
import shlex
import time
from collections.abc import Mapping, Sequence

import floo_sandbox

from deepgym.sandboxes.protocol import (
    TRUSTED_PATH,
    ExecResult,
    SandboxImage,
    SandboxTimeoutError,
    stopped_error,
)

logger = logging.getLogger(__name__)

APP_NAME = 'deepgym'
# Floo deletes a sandbox this long after creation even if delete() never runs. 24 hours
# matches the Modal provider, so a long run is not cut short by a limit of ours.
LIFETIME_S = 24 * 3600


class FlooSandbox:
    """A running Floo sandbox with no network, or one that reaches only its *egress* hosts."""

    network_blocked = True
    lifetime_s = LIFETIME_S

    def __init__(self, image: str | None = None, egress: Sequence[str] = ()) -> None:
        """Create the sandbox.

        Args:
            image: The registry image to boot, or None for Floo's own Debian image.
            egress: Hostnames Floo lets the sandbox reach; everything else stays blocked.
                Empty blocks all egress.
        """
        self._image = image
        app = floo_sandbox.App.lookup(APP_NAME, create_if_missing=True)
        self._expires_at = time.monotonic() + LIFETIME_S
        self._sandbox = floo_sandbox.Sandbox.create(
            app=app,
            image=(
                floo_sandbox.Image.from_registry(image)
                if image
                else floo_sandbox.Image.debian_slim(python_version='3.12')
            ),
            timeout=LIFETIME_S,
            block_network=not egress,
            outbound_domain_allowlist=list(egress) if egress else None,
        )
        # With egress the sandbox is online, so sessions isolate untrusted code themselves.
        self.network_blocked = not egress
        self.id = self._sandbox.object_id

    def booted_image(self) -> SandboxImage:
        """Return the registry image given, or None for Floo's own Debian image; no digest."""
        if self._image is None:
            reason = 'Floo built its own Debian image (Python 3.12) and reports no digest'
        else:
            reason = 'Floo reports no digest for the image it booted'
        return SandboxImage(self._image, None, reason)

    def exec(
        self,
        command: str,
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout: int | None = None,
    ) -> ExecResult:
        """Run *command* with sh as root; output is stdout followed by stderr.

        Raises:
            SandboxTimeoutError: If the command outruns *timeout* seconds.
            SandboxDiedError: If Floo terminated the sandbox during the command.
            SandboxExpiredError: If Floo retired it at the end of its lifetime (see
                :func:`~deepgym.sandboxes.protocol.stopped_error`).
        """
        start = time.monotonic()
        try:
            process = self._sandbox.exec(
                '/bin/sh', '-c', command, workdir=cwd, env=dict(env) if env else None,
                timeout=timeout,
            )  # fmt: skip
            output = process.stdout.read() + process.stderr.read()
            exit_code = process.wait()
        except floo_sandbox.Error as exc:
            if self._stopped():
                message = f'Floo sandbox {self.id} was terminated: {exc}'
                raise stopped_error(message, self._expires_at) from exc
            raise
        if exit_code != 0 and self._stopped():
            message = f'Floo sandbox {self.id} was terminated: {output}'
            raise stopped_error(message, self._expires_at, output)
        # Floo kills an exec at its timeout and reports only a failed exit.
        if timeout and exit_code != 0 and time.monotonic() - start >= timeout:
            raise SandboxTimeoutError(f'command exceeded {timeout}s', output)
        return ExecResult(exit_code, output)

    def _stopped(self) -> bool:
        """Whether the sandbox itself has finished; False if Floo can't say."""
        try:
            return self._sandbox.poll() is not None
        except floo_sandbox.Error:
            return False

    def upload(self, content: bytes, path: str) -> None:
        """Write *content* to *path*, creating parent directories."""
        folder = shlex.quote(posixpath.dirname(path))
        self.exec(f'PATH={TRUSTED_PATH} mkdir -p {folder}', timeout=60)
        self._sandbox.filesystem.write_bytes(content, path)

    def delete(self) -> bool:
        """Terminate the sandbox (a no-op once it has finished); errors are logged.

        Returns:
            False if Floo reported a failure.
        """
        try:
            self._sandbox.terminate()
        except floo_sandbox.Error:
            logger.warning('Failed to delete floo sandbox %s', self.id)
            return False
        return True
