"""Modal Sandboxes (extra ``modal``): containers on Modal's cloud, created with
``block_network=True`` so Modal itself stops all egress, or with an outbound policy that
allows only the hosts a CLI agent's model provider is reached at. Harbor can request public
internet for a single phase. Credentials come from ``modal token set`` or
MODAL_TOKEN_ID / MODAL_TOKEN_SECRET.
"""

from __future__ import annotations

import logging
import posixpath
import shlex
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from uuid import uuid4

import modal

from deepgym.exceptions import IncompatibleTaskError, SandboxError
from deepgym.sandboxes import open_now
from deepgym.sandboxes.availability import provider_api
from deepgym.sandboxes.protocol import MODAL_LIFETIME_S as LIFETIME_S
from deepgym.sandboxes.protocol import (
    TRUSTED_PATH,
    ExecResult,
    SandboxImage,
    SandboxResources,
    SandboxTimeoutError,
    stopped_error,
)

logger = logging.getLogger(__name__)

APP_NAME = 'deepgym'

_NEWS_S = 1
"""How long after a call failed Modal is asked again whether the sandbox stopped."""


def _network(egress: Sequence[str]) -> dict[str, object]:
    """Return Modal's network options: no egress, or TLS on port 443 to *egress* only.

    Raises:
        SandboxError: If *egress* is given and the installed modal has no outbound policy.
    """
    if not egress:
        return {'block_network': True}
    if not hasattr(modal, 'OutboundRoute'):
        raise SandboxError(
            'The installed modal cannot limit egress to named hosts: that needs modal 1.7 '
            'or newer, which needs Python 3.11 or newer'
        )
    routes = [modal.OutboundRoute.tls(domains=list(egress)), modal.OutboundRoute.any().block()]
    return {'outbound_policy': modal.OutboundPolicy(routes=routes)}


class ModalSandbox:
    """A running Modal sandbox, offline by default."""

    network_blocked = True
    lifetime_s = LIFETIME_S
    cleared: Mapping[str, str] = {}

    @provider_api('modal')
    def __init__(
        self,
        image: str | None = None,
        egress: Sequence[str] = (),
        *,
        internet: bool = False,
        resources: SandboxResources = SandboxResources(),
    ) -> None:
        """Create the sandbox.

        Args:
            image: The registry image to boot, or None for Modal's own Debian image.
            egress: Hostnames Modal lets the sandbox reach, matched by the TLS server name
                on port 443; everything else stays blocked.
            internet: Give a Harbor phase public internet.
            resources: Minimum physical CPU cores and memory in MiB.
        """
        self._image = image
        app = modal.App.lookup(APP_NAME, create_if_missing=True)
        self._expires_at = time.monotonic() + LIFETIME_S
        image_spec = (
            modal.Image.from_registry(image)
            if image
            else modal.Image.debian_slim(python_version='3.12')
        )
        network = {'block_network': False} if internet else _network(egress)
        try:
            self._sandbox = modal.Sandbox.create(
                'sleep', 'infinity',
                app=app,
                tags={'deepgym_sandbox': uuid4().hex},
                image=image_spec,
                cpu=resources.cpus,
                memory=resources.memory_mb,
                timeout=LIFETIME_S,
                **network,
            )  # fmt: skip
        except (modal.exception.InvalidError, modal.exception.ResourceExhaustedError) as exc:
            if resources == SandboxResources() or (
                isinstance(exc, modal.exception.InvalidError)
                and not any(word in str(exc).lower() for word in ('cpu', 'memory'))
            ):
                raise
            raise IncompatibleTaskError(f'Modal refused the requested {resources}: {exc}') from exc
        self.network_blocked = not (internet or egress)
        self.id = self._sandbox.object_id

    def booted_image(self) -> SandboxImage:
        """Return the registry image given, or None for Modal's own Debian image; no digest."""
        if self._image is None:
            reason = 'Modal built its own Debian image (Python 3.12) and reports no digest'
        else:
            reason = 'Modal reports no digest for the image it booted'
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
            SandboxDiedError: If Modal terminated the sandbox during the command.
            SandboxExpiredError: If Modal retired it at the end of its lifetime (see
                :func:`~deepgym.sandboxes.protocol.stopped_error`).
        """
        start = time.monotonic()
        with self._calling():
            process = self._sandbox.exec(
                '/bin/sh', '-c', command, workdir=cwd, env=dict(env) if env else None,
                timeout=timeout,
            )  # fmt: skip
            output = process.stdout.read() + process.stderr.read()
            exit_code = process.wait()
        if exit_code != 0 and self._stopped():
            message = f'Modal sandbox {self.id} was terminated: {output}'
            raise stopped_error(message, self._expires_at, output)
        # Modal kills an exec at its timeout and reports only a failed exit.
        if timeout and exit_code != 0 and time.monotonic() - start >= timeout:
            raise SandboxTimeoutError(f'command exceeded {timeout}s', output)
        return ExecResult(exit_code, output)

    @contextmanager
    def _calling(self) -> Iterator[None]:
        """A call into the sandbox. What ran there may have stopped it, and so be why the call
        failed, however Modal words that: terminated, not found, or a connection that its client
        lost, which is none of Modal's errors. So Modal is asked, and once more after
        :data:`_NEWS_S`, since it may report a stop a moment late.

        Raises:
            SandboxDiedError: In place of the call's error, if the sandbox stopped.
            SandboxExpiredError: So too, if Modal retired it at the end of its lifetime.
        """
        try:
            yield
        except Exception as exc:
            stopped = isinstance(exc, modal.exception.SandboxTerminatedError) or self._stopped()
            if not stopped:
                time.sleep(_NEWS_S)
                stopped = self._stopped()
            if stopped:
                message = f'Modal sandbox {self.id} was terminated: {exc}'
                raise stopped_error(message, self._expires_at) from exc
            raise

    def _stopped(self) -> bool:
        """Whether the sandbox itself has finished; False if Modal can't say."""
        try:
            return self._sandbox.poll() is not None
        except Exception:
            return False

    def upload(self, content: bytes, path: str) -> None:
        """Write *content* to *path*, creating parent directories."""
        folder = shlex.quote(posixpath.dirname(path))
        make = f'PATH={TRUSTED_PATH} mkdir -p {folder}'
        self.exec(make, cwd='/', env=self.cleared, timeout=60)
        with self._calling():
            self._sandbox.filesystem.write_bytes(content, path)

    def delete(self) -> bool:
        """Terminate the sandbox (a no-op once it has finished); errors are logged.

        Returns:
            False if Modal reported a failure.
        """
        try:
            self._sandbox.terminate()
        except modal.exception.Error:
            logger.warning('Failed to delete modal sandbox %s', self.id)
            return False
        open_now.discard(self)
        return True
