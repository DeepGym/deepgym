"""Daytona (extra ``daytona``): cloud or self-hosted sandboxes.

:class:`DaytonaSandbox` is the provider the judge and live sessions use, and
:class:`~deepgym.sandboxes.daytona.desktop.DaytonaDesktop` drives its desktop.
``create_sandbox`` and ``cleanup_sandbox`` hand out raw Daytona sandboxes for code
that needs Daytona's full API (SWE-bench Pro).
"""

from __future__ import annotations

import logging
import math
import posixpath
import re
import shlex
import threading
import time
import weakref
from collections.abc import Mapping
from types import ModuleType
from typing import TYPE_CHECKING
from uuid import uuid4

from deepgym.error_text import error_text
from deepgym.exceptions import SandboxDiedError, SandboxError
from deepgym.models import Environment, MultiTurnEnvironment
from deepgym.sandboxes import open_now
from deepgym.sandboxes.availability import provider_error
from deepgym.sandboxes.protocol import (
    TIMEOUT_EXIT_CODES,
    TRUSTED_PATH,
    ExecResult,
    SandboxImage,
    SandboxTimeoutError,
)

if TYPE_CHECKING:
    from daytona import (
        AsyncSandbox,
        CreateSandboxFromImageParams,
        CreateSandboxFromSnapshotParams,
        Daytona,
        ExecuteResponse,
        Sandbox,
    )
    from daytona._sync.computer_use import ComputerUse

logger = logging.getLogger(__name__)

# How much longer than the command's own deadline Daytona waits for it to end.
_WAIT_GRACE_S = 15
# Prints root if the image's default user is root, else makes that user's upload staging dir.
_ROOT_PROBE = '[ "$(id -u)" = 0 ] && echo root || mktemp -d'
# How a default user that isn't root runs commands as root (a passwordless sudoer).
_SUDO = '/usr/bin/sudo -n -E '
# A create the client gave up on can still finish on Daytona about a minute later (seen at
# 70 s), and Daytona refuses to delete a sandbox while it is being created, so a failed
# create keeps looking for its labelled sandbox this long, every LEAK_SWEEP_EVERY_S.
LEAK_SWEEP_S = 300.0
LEAK_SWEEP_EVERY_S = 10.0
# The client waits for a listing without end unless told: a Daytona that hangs would never let go.
LEAK_LIST_S = 10.0
# Daytona stops a sandbox that gets no call for 15 minutes (its default auto-stop) and
# deletes an ephemeral one when it stops. A session's host can wait longer than that on one
# model reply, so an open session reports activity this often. A report that fails is made
# once more at once, so one dead connection does not cost a round. A request that gets no
# answer is given up after KEEP_ALIVE_REQUEST_S: two such rounds in a row can fail and the
# third still starts inside the 15 minutes. A connect that gets no answer is tried four
# times by the client, so such a round can last four minutes and the next starts four
# minutes after it ends.
KEEP_ALIVE_EVERY_S = 240.0
KEEP_ALIVE_REQUEST_S = 30.0


def _sdk() -> ModuleType:
    """Import the daytona SDK.

    Raises:
        SandboxError: If it isn't installed.
    """
    try:
        import daytona
    except ImportError as exc:
        raise SandboxError(
            "daytona is required. Install it with: pip install 'deepgym[daytona]'"
        ) from exc
    return daytona


def create_params(
    env: Environment,
) -> CreateSandboxFromSnapshotParams | CreateSandboxFromImageParams:
    """Return params for an ephemeral judge sandbox: ``env.snapshot``, else ``env.image``,
    else a Debian Python 3.12 image.

    Raises:
        SandboxError: If the daytona SDK is missing.
    """
    sdk = _sdk()
    if env.snapshot:
        return sdk.CreateSandboxFromSnapshotParams(snapshot=env.snapshot, ephemeral=True)
    image = sdk.Image.base(env.image) if env.image else sdk.Image.debian_slim('3.12')
    return sdk.CreateSandboxFromImageParams(image=image, ephemeral=True)


def _session_params(
    env: MultiTurnEnvironment,
) -> CreateSandboxFromSnapshotParams | CreateSandboxFromImageParams:
    """Return params for an ephemeral session sandbox, network-blocked by default: ``env.image``
    unless a snapshot is set, else ``env.snapshot`` or Daytona's default snapshot (the
    one with a desktop). Only explicit CLI provider egress unblocks the trusted root
    proxy; SandboxBackend still isolates agent, service and verifier networking.

    Raises:
        SandboxError: If the daytona SDK is missing.
    """
    sdk = _sdk()
    options = {'ephemeral': True, 'network_block_all': not env.cli_provider_egress}
    if env.volumes:
        options['volumes'] = [
            sdk.VolumeMount(volume_id=v.volume_id, mount_path=v.mount_path, subpath=v.subpath)
            for v in env.volumes
        ]
    if env.image and not env.snapshot:
        return sdk.CreateSandboxFromImageParams(image=sdk.Image.base(env.image), **options)
    return sdk.CreateSandboxFromSnapshotParams(snapshot=env.snapshot, **options)


def create_sandbox(env: Environment, daytona: Daytona) -> Sandbox:
    """Create a raw Daytona sandbox from :func:`create_params`.

    Raises:
        SandboxError: If the daytona SDK is missing or creation fails.
    """
    params = create_params(env)
    try:
        return daytona.create(params)
    except Exception as exc:
        raise _not_created(exc) from exc


def _not_created(exc: Exception) -> SandboxError:
    return provider_error('daytona', exc) or SandboxError(f'Failed to create sandbox: {exc}')


def cleanup_sandbox(sandbox: Sandbox, daytona: Daytona, *, wait: bool = False) -> bool:
    """Delete a raw Daytona sandbox, logging rather than raising errors.

    Returns:
        False if Daytona reported a failure; True once the sandbox is gone, including when
        Daytona no longer knows it (404).
    """
    try:
        daytona.delete(sandbox, wait=wait)
    except Exception as exc:
        if getattr(exc, 'status_code', None) == 404:
            return True
        logger.warning('Failed to clean up sandbox %s', getattr(sandbox, 'id', '?'))
        return False
    return True


def _delete_labelled(daytona: Daytona, label: dict[str, str]) -> bool | None:
    """Delete every sandbox carrying *label*.

    Returns:
        None if no sandbox carries it, True once every one that does is deleted, False if
        the listing or a delete failed.
    """
    try:
        query = _sdk().ListSandboxesQuery(labels=label)
        found = list(daytona.list(query, request_timeout=LEAK_LIST_S))
    except Exception:
        return False
    if not found:
        return None
    return all([cleanup_sandbox(sandbox, daytona) for sandbox in found])


def sweep_labelled(
    daytona: Daytona,
    label: dict[str, str],
    seconds: float = LEAK_SWEEP_S,
    every: float = LEAK_SWEEP_EVERY_S,
) -> bool | None:
    """Keep deleting sandboxes carrying *label* until one is deleted or *seconds* pass.

    Returns:
        The last :func:`_delete_labelled` outcome; False (logged) means a labelled sandbox
        may still be running until Daytona auto-stops it.
    """
    end = time.monotonic() + seconds
    outcome = _delete_labelled(daytona, label)
    while outcome is not True and time.monotonic() < end:
        time.sleep(every)
        outcome = _delete_labelled(daytona, label)
    if outcome is False:
        logger.warning('Could not delete a sandbox labelled %s; Daytona auto-stops it', label)
    return outcome


def _keep_alive(sandbox: Sandbox, closed: threading.Event) -> None:
    """Report activity for *sandbox* to Daytona every KEEP_ALIVE_EVERY_S until *closed* is set.

    A report that fails is made once more at once: a pooled connection that the other end
    closed while it sat idle fails the first request sent on it. A round that fails twice is
    logged, and the next round tries again. This holds no reference to the session's own
    object, so that object can be collected while this runs.
    """
    while not closed.wait(KEEP_ALIVE_EVERY_S):
        for last in (False, True):
            try:
                sandbox.refresh_activity(request_timeout=KEEP_ALIVE_REQUEST_S)
                break
            except Exception as exc:
                if last and not closed.is_set():
                    said = error_text(exc)
                    logger.warning('Could not report activity for sandbox %s: %s', sandbox.id, said)


def _clean_up_failed_create(daytona: Daytona, label: dict[str, str]) -> None:
    """Delete the sandbox a failed create left, now or, if Daytona is still making it, later."""
    if _delete_labelled(daytona, label) is not True:
        # ponytail: a daemon thread dies with the process; Daytona's auto-stop covers that.
        threading.Thread(target=sweep_labelled, args=(daytona, label), daemon=True).start()


def snapshot_digest(ref: str | None) -> str | None:
    """Return the image digest a Daytona snapshot reference carries, or None if it carries none.

    Daytona stores a snapshot of a registry image as ``<registry>/daytona-<hex>:daytona``,
    where ``<hex>`` is that image's registry digest (checked against Docker Hub for
    ``daytonaio/sandbox:0.8.0`` and three other images).
    """
    # ponytail: an observed Daytona naming scheme, not a documented API; if Daytona drops it,
    # traces fall back to "no digest". Use a digest field once Daytona's API has one.
    match = re.fullmatch(r'[^@]+/daytona-([0-9a-f]{64}):daytona', ref or '')
    return f'sha256:{match[1]}' if match else None


def is_timeout(exc: Exception) -> bool:
    """Return True if a Daytona exec failed because the command outran its timeout."""
    try:
        from daytona import DaytonaProcessExecutionTimeoutError
    except ImportError:
        return False
    return isinstance(exc, DaytonaProcessExecutionTimeoutError)


def _timed(command: str, timeout: float | None, sudo: str = '') -> tuple[str, int | None]:
    """Return *command* as Daytona should run it with sh, and how long Daytona should wait.

    The deadline is enforced in the sandbox by coreutils ``timeout``, as on E2B, so a
    command that outruns it still returns what it printed (Daytona's own timeout returns
    nothing); Daytona waits a little longer.
    """
    if timeout:
        command = f'/usr/bin/timeout --kill-after=2 {timeout} /bin/sh -c {shlex.quote(command)}'
    wait = math.ceil(timeout + _WAIT_GRACE_S) if timeout else None
    return f'{sudo}/bin/sh -c {shlex.quote(command)}', wait


def _result(response: ExecuteResponse, timeout: float | None, start: float) -> ExecResult:
    """Return Daytona's *response* to a command :func:`_timed` wrapped, started at *start*.

    Raises:
        SandboxTimeoutError: With what the command printed, if it outran *timeout* seconds.
    """
    if timeout and response.exit_code in TIMEOUT_EXIT_CODES:
        if time.monotonic() - start >= timeout:
            raise SandboxTimeoutError(f'command exceeded {timeout}s', response.result)
    return ExecResult(response.exit_code, response.result)


def _move_staged(staged: str, path: str) -> str:
    """Return the root command that moves an upload from *staged* to *path*."""
    src, dst = shlex.quote(staged), shlex.quote(path)
    return (
        f'PATH={TRUSTED_PATH}; mkdir -p {shlex.quote(posixpath.dirname(path))} && '
        f'cat {src} > {dst}; '
        f'status=$?; rm -f {src}; exit $status'
    )


class AsyncDaytonaSandbox:
    """A sandbox of Daytona's async client, run as root as :class:`DaytonaSandbox` runs one:
    commands go through sudo, and uploads through a staging directory, where the image's
    default user isn't root. Make one with :meth:`as_root`."""

    def __init__(self, sandbox: AsyncSandbox, sudo: str = '', stage: str = '') -> None:
        self._sandbox, self._sudo, self._stage = sandbox, sudo, stage

    @classmethod
    async def as_root(cls, sandbox: AsyncSandbox) -> AsyncDaytonaSandbox:
        """Wrap *sandbox*, finding out how its default user acts as root.

        Raises:
            SandboxError: If the sandbox can't say.
        """
        probe = await cls(sandbox).exec(_ROOT_PROBE, timeout=30)
        stage = probe.output.strip()
        if probe.exit_code != 0 or not stage:
            raise SandboxError(f'Could not prepare the sandbox: {probe.output}')
        return cls(sandbox) if stage == 'root' else cls(sandbox, _SUDO, stage)

    async def exec(
        self, command: str, *, env: Mapping[str, str] | None = None, timeout: float | None = None
    ) -> ExecResult:
        """Run *command* with sh as root, as :meth:`DaytonaSandbox.exec` does.

        Raises:
            SandboxTimeoutError: If the command outruns *timeout* seconds.
        """
        command, wait = _timed(command, timeout, self._sudo)
        start = time.monotonic()
        try:
            response = await self._sandbox.process.exec(
                command, env=dict(env) if env else None, timeout=wait
            )
        except Exception as exc:
            if is_timeout(exc):
                raise SandboxTimeoutError(f'command exceeded {timeout}s') from exc
            raise
        return _result(response, timeout, start)

    async def upload(self, content: bytes, path: str) -> None:
        """Write *content* to *path* as root, creating parent directories.

        Raises:
            SandboxError: If root can't move the staged file into place.
        """
        staged = f'{self._stage}/{uuid4().hex}' if self._stage else path
        await self._sandbox.fs.upload_file(content, staged)
        if not self._stage:
            return
        moved = await self.exec(_move_staged(staged, path), timeout=60)
        if moved.exit_code != 0:
            raise SandboxError(f'Failed to upload {path}: {moved.output}')


class DaytonaSandbox:
    """A Daytona sandbox, deleted by :meth:`delete`.

    ``exec`` and ``upload`` act as root, as the :class:`~deepgym.sandboxes.Sandbox`
    protocol requires. Daytona runs both as the image's default user, which on its
    default snapshot is a passwordless sudoer, so there commands go through ``sudo``
    and uploads land in that user's private directory before root moves them.

    ``network_blocked`` stays False even with ``network_block_all``: Daytona serves its
    toolbox API (run any command as that sudoer) on loopback, so untrusted code must
    always get its own network namespace here.
    """

    network_blocked = False
    lifetime_s = None
    cleared: Mapping[str, str] = {}
    # Run first on a new sandbox: prints root if its commands already run as root, else the
    # upload staging dir of the sudoer they run as.
    _root_probe = _ROOT_PROBE

    def __init__(self, daytona: Daytona, env: Environment | MultiTurnEnvironment) -> None:
        """Create a sandbox for *env*.

        A single run gets :func:`create_params`. A live session (a multi-turn *env*)
        gets its image or Daytona's default snapshot, which has the desktop, with the
        network blocked unless CLI provider egress is requested, and ``setup_timeout``
        to boot; deleting it waits until Daytona
        confirms it is gone, because the HTTP API frees a session slot on close. While it
        is open it reports activity to Daytona (see ``KEEP_ALIVE_EVERY_S``).

        Raises:
            SandboxError: If creation fails or the sandbox can't be reached.
        """
        self._daytona = daytona
        self._image = env.image
        self._session = isinstance(env, MultiTurnEnvironment)
        self._closed = threading.Event()
        params = _session_params(env) if self._session else create_params(env)
        # Daytona sometimes boots its default snapshot as a busybox rootfs with no coreutils,
        # where the first command can't start. Nothing of the policy has run yet, so that
        # sandbox is replaced once before the run ends without a verdict.
        for attempt in (1, 2):
            # A label lets us find and delete the sandbox if create() fails after allocating it.
            label = {'deepgym_sandbox': uuid4().hex}
            with open_now.starting():
                try:
                    self._sandbox = daytona.create(
                        params.model_copy(update={'labels': label}),
                        timeout=env.setup_timeout if self._session else 60,
                    )
                except Exception as exc:
                    _clean_up_failed_create(daytona, label)
                    raise _not_created(exc) from exc
                self.id = str(getattr(self._sandbox, 'id', 'unknown'))
                open_now.add(self)
            self._sudo = ''
            self._stage = ''
            try:
                probe = self.exec(self._root_probe, timeout=30)
            except Exception as exc:
                self.delete()
                raise SandboxError(f'Sandbox {self.id} is not reachable: {exc}') from exc
            stage = probe.output.strip()
            if probe.exit_code == 0 and stage:
                break
            self.delete()
            if attempt == 2:
                raise SandboxError(f'Could not prepare sandbox {self.id}: {probe.output}')
            logger.warning('Replacing sandbox %s, which could not run: %s', self.id, stage)
        if stage != 'root':
            self._sudo, self._stage = _SUDO, stage
        if self._session:
            # A new event: deleting a sandbox that was replaced above set the first one.
            closed = self._closed = threading.Event()
            # The reports stop when the session is deleted, when it is dropped without that,
            # and (a daemon thread) when the process ends. Daytona's auto-stop then removes
            # a sandbox that was left behind, so none of the three leaks one.
            weakref.finalize(self, closed.set)
            threading.Thread(
                target=_keep_alive,
                args=(self._sandbox, closed),
                name=f'daytona-keep-alive-{self.id}',
                daemon=True,
            ).start()

    @property
    def computer_use(self) -> ComputerUse:
        """Daytona's desktop API for this sandbox."""
        return self._sandbox.computer_use

    def booted_image(self) -> SandboxImage:
        """Return the image the sandbox booted and its digest, as Daytona reports them.

        Only a snapshot of a registry image has a digest: Daytona's default snapshot, or one
        the environment names. A sandbox Daytona built, from the environment's image or a
        Dockerfile, comes with a build reference but no digest of what it pulled.
        """
        name = self._sandbox.snapshot
        if not name:
            return SandboxImage(
                self._image, None, 'Daytona built the sandbox and reports no digest'
            )
        try:
            snapshot = self._daytona.snapshot.get(name)
        except Exception as exc:
            return SandboxImage(name, None, f'could not look up Daytona snapshot {name}: {exc}')
        digest = None if snapshot.build_info else snapshot_digest(snapshot.ref)
        if snapshot.image_name and digest:
            return SandboxImage(snapshot.image_name, digest, None)
        reason = f'Daytona reports no registry digest for snapshot {name}'
        return SandboxImage(snapshot.image_name or name, None, reason)

    def exec(
        self,
        command: str,
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> ExecResult:
        """Run *command* with sh as root, its deadline enforced in the sandbox (see
        :func:`_timed`).

        Raises:
            SandboxTimeoutError: If the command outruns *timeout* seconds.
            SandboxDiedError: If the sandbox stopped during the command.
        """
        command, wait = _timed(command, timeout, self._sudo)
        start = time.monotonic()
        try:
            response = self._sandbox.process.exec(
                command, cwd=cwd, env=dict(env) if env else None, timeout=wait
            )
        except Exception as exc:
            if is_timeout(exc):
                raise SandboxTimeoutError(f'command exceeded {timeout}s') from exc
            self._raise_if_stopped(exc)
            raise
        return _result(response, timeout, start)

    def _raise_if_stopped(self, exc: Exception) -> None:
        """Raise what a call that failed with *exc* means if the sandbox stopped: Daytona's
        own error when its record says it evicted the sandbox or timed it out in its queue (a
        provider failure, whatever the call raised), else :class:`SandboxDiedError`. Return
        if it still runs or Daytona can't say."""
        try:
            self._sandbox.refresh_data()
        except Exception:
            return
        from daytona import DaytonaQueueTimeoutError, DaytonaSpotEvictedError

        if self._sandbox.spot_evicted_at:
            raise DaytonaSpotEvictedError(f'Daytona evicted sandbox {self.id}: {exc}') from exc
        if self._sandbox.queue_timed_out_at:
            message = f'Daytona timed out sandbox {self.id} in its queue: {exc}'
            raise DaytonaQueueTimeoutError(message) from exc
        provider_did_it = isinstance(exc, DaytonaSpotEvictedError | DaytonaQueueTimeoutError)
        if self._sandbox.state != 'started' and not provider_did_it:
            raise SandboxDiedError(f'Daytona sandbox {self.id} stopped: {exc}') from exc

    def upload(self, content: bytes, path: str) -> None:
        """Write *content* to *path* as root, creating parent directories.

        Raises:
            SandboxDiedError: If the sandbox has stopped.
            SandboxError: If root can't move the staged file into place.
        """
        staged = f'{self._stage}/{uuid4().hex}' if self._stage else path
        try:
            self._sandbox.fs.upload_file(content, staged)
        except Exception as exc:
            self._raise_if_stopped(exc)
            raise
        if not self._stage:
            return
        # The image user's own home can be the agent's work folder.
        env = {**self.cleared, 'HOME': '/'}
        moved = self.exec(_move_staged(staged, path), cwd='/', env=env, timeout=60)
        if moved.exit_code != 0:
            raise SandboxError(f'Failed to upload {path}: {moved.output}')

    def delete(self) -> bool:
        """Delete the sandbox; errors are logged. Return False if Daytona reported a failure."""
        self._closed.set()
        gone = cleanup_sandbox(self._sandbox, self._daytona, wait=self._session)
        if gone:
            open_now.discard(self)
        return gone
