"""E2B (extra ``e2b``): Firecracker microVMs on E2B's cloud, created with
``allow_internet_access=False`` so E2B itself stops all egress, or with an allowlist of the
hosts a CLI agent's model provider is reached at. Harbor can request public internet for
a single phase. Needs E2B_API_KEY.

The default template's user is ``user``; every call here passes ``user='root'``.
"""

from __future__ import annotations

import logging
import re
import shlex
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from uuid import uuid4

from e2b import ALL_TRAFFIC, SandboxException, SandboxNotRunningException
from e2b import Sandbox as E2BClient

from deepgym.exceptions import SandboxError
from deepgym.sandboxes.availability import provider_api
from deepgym.sandboxes.e2b.exec_output import new_record, wrapped
from deepgym.sandboxes.e2b.exec_record import run
from deepgym.sandboxes.protocol import E2B_LIFETIME_S as LIFETIME_S
from deepgym.sandboxes.protocol import (
    E2B_SNAPSHOT_MODE,
    TRUSTED_PATH,
    ExecResult,
    SandboxImage,
    stopped_error,
)

logger = logging.getLogger(__name__)

# E2B refuses a lifetime the account's plan does not allow, and its message names the plan's
# own limit in whole hours (one on a Hobby plan).
_PLAN_LIMIT = re.compile(r'Timeout cannot be greater than (\d+) hours')
# How much longer than the command's own deadline the SDK waits for it to end.
_WAIT_GRACE_S = 15
# E2B ends every template build by making /usr/local writable by every user, and puts its
# own daemon in /usr/bin the same way. Root runs programs from both, so each sandbox takes
# group and other write access off /usr/local and every folder on root's PATH as it boots,
# before anything else runs in it. A sandbox that can't be sealed is deleted, not used.
# Recursive chmod skips links. The desktop template links /usr/bin/code to a group-writable
# program under /usr/share. Seal linked regular files owned by root too, without following
# links to directories. Session setup still checks every owner and path component.
_SEAL_ROOT_PATH = f"""set -eu
for folder in /usr/local {TRUSTED_PATH.replace(':', ' ')}; do
  [ -e "$folder" ] || continue
  chmod -R go-w "$folder" || exit 1
  set --
  for program in "$folder"/*; do
    if [ -L "$program" ] && [ -f "$program" ] && [ -O "$program" ]; then
      set -- "$@" "$program"
    fi
  done
  if [ "$#" -gt 0 ]; then chmod go-w "$@"; fi
done"""
# Sealing the default template takes under a second; this only ends a boot that hangs.
_SEAL_TIMEOUT_S = 600


class E2BSandbox:
    """A running E2B sandbox, offline by default.

    E2B keeps it for ``lifetime_s`` seconds: LIFETIME_S, or the longest the account's plan
    allows where that is less.
    """

    network_blocked = True

    def __init__(
        self,
        template: str | None = None,
        egress: Sequence[str] = (),
        *,
        internet: bool = False,
        lifetime_s: int | None = None,
    ) -> None:
        """Create the sandbox, asking once more for the plan's own lifetime if E2B refuses
        LIFETIME_S because of the plan.

        Args:
            template: The E2B template to boot, or None for E2B's default.
            egress: Hostnames E2B lets the sandbox reach, matched by the TLS server name on
                port 443 or the Host header on port 80. E2B then also allows all traffic to
                its default DNS server, 8.8.8.8; everything else stays blocked. Empty
                blocks all egress by default.
            internet: Give a Harbor phase public internet.
            lifetime_s: How long E2B keeps it, if not for LIFETIME_S.
        """
        self._template = template
        self.network_blocked = not (internet or egress)
        # The records of commands that ended, for the next command to delete.
        self._spent: list[str] = []
        self._spent_lock = threading.Lock()  # commands can run beside each other
        try:
            self._create(lifetime_s or LIFETIME_S, egress)
        except SandboxException as exc:
            allowed = _PLAN_LIMIT.search(str(exc))
            if allowed is None:
                raise
            hours = int(allowed[1])
            logger.warning(
                'This E2B plan limits sandboxes to %d h, not the %d h asked for: a run that '
                'takes longer ends when E2B retires its sandbox',
                hours,
                LIFETIME_S // 3600,
            )
            self._create(hours * 3600, egress)
        self.id = self._sandbox.sandbox_id
        try:
            sealed = self.exec(_SEAL_ROOT_PATH, timeout=_SEAL_TIMEOUT_S)
            if sealed.exit_code != 0:
                raise SandboxError(f'Could not seal E2B sandbox {self.id}: {sealed.output}')
        except BaseException:
            self.delete()
            raise

    def _create(self, lifetime_s: int, egress: Sequence[str]) -> None:
        """Ask E2B for the sandbox, to be kept for *lifetime_s* seconds."""
        self.lifetime_s = lifetime_s
        self._expires_at = time.monotonic() + lifetime_s
        with provider_api('e2b'):
            self._sandbox = E2BClient.create(
                template=self._template,
                metadata={'deepgym_sandbox': uuid4().hex},
                timeout=lifetime_s,
                # False denies all egress, which an allowlist states itself.
                allow_internet_access=None if egress else not self.network_blocked,
                network={'allow_out': list(egress), 'deny_out': [ALL_TRAFFIC]} if egress else None,
            )

    def booted_image(self) -> SandboxImage:
        """Return the template the sandbox booted (E2B's default if none was given); no digest."""
        template = self._template or E2BClient.default_template
        return SandboxImage(template, None, 'E2B boots templates, which have no image digest')

    def exec(
        self,
        command: str,
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> ExecResult:
        """Run *command* with ``/bin/sh -c`` as root; output is stdout followed by stderr.

        E2B's own timeout kills only the command's shell and leaves what it started running,
        so the deadline is enforced in the sandbox by coreutils ``timeout``, which kills the
        command's process group before this returns. If E2B loses the command's stream (a
        proxy or load balancer ends it, E2B's front end answers 502, or E2B gives up
        early), E2B is asked about the command's process until it ends, and what it printed
        is read from the copies it keeps in the sandbox (see
        :mod:`~deepgym.sandboxes.e2b.exec_record` and
        :mod:`~deepgym.sandboxes.e2b.exec_output`).

        Raises:
            SandboxTimeoutError: If the command outruns *timeout* seconds.
            SandboxDiedError: If the sandbox stopped running during the command.
            SandboxExpiredError: If E2B retired it at the end of its lifetime (see
                :func:`~deepgym.sandboxes.protocol.stopped_error`).
            SandboxError: If E2B lost the command and can't say how it ended, gave no news
                of it for :data:`~deepgym.sandboxes.e2b.exec_record.UNREACHABLE_S` seconds,
                or its copies are incomplete; chained to E2B's error, so no verdict.
        """
        quoted = shlex.quote(command)
        program = (
            f'/usr/bin/timeout --kill-after=2 {timeout} /bin/sh -c {quoted}'
            if timeout
            else f'/bin/sh -c {quoted}'
        )
        envs = dict(env) if env else None
        if envs and envs.get('PATH') == '':
            # E2B starts each command from a login shell, whose /etc/profile runs id(1).
            # With the empty PATH a session passes to clear the image's, that fails and
            # its errors join the command's output. Root's profile sets this PATH anyway.
            envs['PATH'] = TRUSTED_PATH
        record = new_record()
        with self._spent_lock:
            spent, self._spent = self._spent, []
        try:
            return run(
                self._sandbox,
                wrapped(program, record, spent),
                record,
                sandbox=self.id,
                cwd=cwd,
                envs=envs,
                timeout=timeout or None,
                wait_s=timeout + _WAIT_GRACE_S if timeout else self.lifetime_s,
                last=self._expires_at,
            )
        # It subclasses TimeoutException, but means the sandbox stopped.
        except SandboxNotRunningException as exc:
            raise self._stopped(exc) from exc
        finally:
            with self._spent_lock:
                self._spent.append(record)

    def upload(self, content: bytes, path: str) -> None:
        """Write *content* to *path* as root (E2B creates parent directories).

        Raises:
            SandboxDiedError: If the sandbox has stopped running.
            SandboxExpiredError: If E2B retired it at the end of its lifetime.
        """
        try:
            self._sandbox.files.write(path, content, user='root')
        except SandboxNotRunningException as exc:
            raise self._stopped(exc) from exc

    def _stopped(self, exc: SandboxNotRunningException) -> SandboxError:
        """Return what E2B reporting the sandbox stopped (*exc*) means."""
        return stopped_error(f'E2B sandbox {self.id} stopped running: {exc}', self._expires_at)

    @contextmanager
    def snapshot(self) -> Iterator[str]:
        """Keep the stopped agent's state only until its fresh grader finishes."""
        name = f'deepgym-{uuid4().hex}'
        with provider_api('e2b'):
            saved = self._sandbox.create_snapshot(name=name, mode=E2B_SNAPSHOT_MODE)
        try:
            yield saved.snapshot_id
        finally:
            # Retry a transient failure once. Preserve the grade or original exception.
            for attempt in (1, 2):
                try:
                    E2BClient.delete_snapshot(saved.snapshot_id)
                    break
                except Exception:
                    logger.warning(
                        'Failed to delete E2B snapshot %s (%s), attempt %d',
                        saved.snapshot_id,
                        name,
                        attempt,
                    )

    def delete(self) -> bool:
        """Kill the sandbox; errors are logged. Return False if E2B reported a failure.

        E2B's kill answers False, without raising, for a sandbox that is already gone.
        """
        try:
            self._sandbox.kill()
        except Exception:
            logger.warning('Failed to delete e2b sandbox %s', self.id)
            return False
        return True
