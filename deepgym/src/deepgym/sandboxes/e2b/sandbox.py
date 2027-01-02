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
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, TypeVar
from uuid import uuid4

import httpx
from e2b import ALL_TRAFFIC, SandboxException, SandboxNotRunningException
from e2b import Sandbox as E2BClient

from deepgym.answer_clock import making_a_sandbox
from deepgym.exceptions import (
    OverdueError,
    SandboxError,
    SandboxUnreachableError,
    SandboxUnresponsiveError,
)
from deepgym.sandboxes import open_now
from deepgym.sandboxes.availability import provider_api, try_plain
from deepgym.sandboxes.e2b import leftovers
from deepgym.sandboxes.e2b.contact import REQUEST_S, UNREACHABLE_S, Contact, daemon_in
from deepgym.sandboxes.e2b.exec_output import new_record, program_call, wrapped
from deepgym.sandboxes.e2b.exec_record import run
from deepgym.sandboxes.e2b.image_env import NO_RECORD, READ, recorded
from deepgym.sandboxes.e2b.seal import SEAL, SEAL_TIMEOUT_S
from deepgym.sandboxes.places import E2B_SANDBOXES
from deepgym.sandboxes.protocol import E2B_LIFETIME_S as LIFETIME_S
from deepgym.sandboxes.protocol import (
    E2B_SNAPSHOT_MODE,
    ExecResult,
    SandboxImage,
    SandboxTimeoutError,
    stopped_error,
)
from deepgym.sandboxes.uploads import File

if TYPE_CHECKING:
    from e2b import SnapshotInfo

logger = logging.getLogger(__name__)

# E2B refuses a lifetime the account's plan does not allow, and its message names the plan's
# own limit in whole hours (one on a Hobby plan).
_PLAN_LIMIT = re.compile(r'Timeout cannot be greater than (\d+) hours')
_longest_s = LIFETIME_S
"""The lifetime to ask for: the plan's own, once E2B has refused LIFETIME_S because of it."""
# How much longer than the command's own deadline the SDK waits for it to end.
_WAIT_GRACE_S = 15
# How long E2B may take to hand over a sandbox. The SDK allows 60 s, just when E2B's API stops
# waiting for the daemon of a new one and hands that over all the same. The SDK takes it for the
# limit of each later request to that sandbox too, so those name their own.
_CREATE_S = 90
# E2B's words, after 70 s, for a sandbox that it found no place for. It says to ask again.
_NO_PLACE = 'Failed to place sandbox'
_AGAIN_S = 1

# The snapshots of sandboxes that something of the policy has run in, while they are kept.
_POLICY_SNAPSHOTS: set[str] = set()

_T = TypeVar('_T')


def _works() -> bool:
    """Whether a fresh sandbox of E2B's starts and runs a command."""
    try:
        try_plain(lambda: E2BSandbox(lifetime_s=120))
    except Exception:
        return False
    return True


class E2BSandbox:
    """A running E2B sandbox, offline by default.

    E2B keeps it for ``lifetime_s`` seconds: LIFETIME_S, or the longest the account's plan
    allows where that is less.
    """

    network_blocked = True
    own_disk = True
    image_note: str | None = None
    on_start: Callable[[], None] | None = None
    """Called once E2B reported the start of the next command, if set for that one."""

    def __init__(
        self,
        template: str | None = None,
        egress: Sequence[str] = (),
        *,
        internet: bool = False,
        lifetime_s: int | None = None,
    ) -> None:
        """Create the sandbox, asking once more for the plan's own lifetime if E2B refuses
        LIFETIME_S because of the plan. The next ones ask for that at once.

        Args:
            template: The E2B template to boot, or None for E2B's default.
            egress: Hostnames E2B lets the sandbox reach, matched by the TLS server name on
                port 443 or the Host header on port 80. E2B then also allows all traffic to
                its default DNS server, 8.8.8.8; everything else stays blocked. Empty
                blocks all egress by default.
            internet: Give a Harbor phase public internet.
            lifetime_s: How long E2B keeps it, if not for LIFETIME_S.
        """
        global _longest_s
        self._template = template
        self.network_blocked = not (internet or egress)
        # The records of commands that ended, for the next command to delete.
        self._spent: list[str] = []
        self._spent_lock = threading.Lock()  # commands can run beside each other
        # One with a short life is there to show whether E2B works, and tries no other for that.
        self._works = None if lifetime_s else _works
        self._daemon: str | None = None
        self._silent: SandboxError | None = None  # why it is not asked again
        self.policy_next, self.policy_ran = False, template in _POLICY_SNAPSHOTS
        # What an image sets is read before the policy runs, never on a machine that it ran on.
        boot = SEAL if self.policy_ran else f'{{ {SEAL} && {READ}; }}'
        try:
            self._create(lifetime_s or _longest_s, egress)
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
            _longest_s = hours * 3600
            self._create(_longest_s, egress)
        self.id = self._sandbox.sandbox_id
        try:
            # From /: the agent whose snapshot this is may have removed the image's own folder.
            sealed = self._twice(
                lambda: self._run(boot, SEAL_TIMEOUT_S, cwd='/'), 'E2B lost its boot'
            )
            if sealed.exit_code != 0:
                raise SandboxError(f'Could not seal E2B sandbox {self.id}: {sealed.output}')
            self._daemon = daemon_in(sealed.output)
            self._image_env, by_env = recorded(sealed.output)
            self.set_by_env = by_env or {}
            if template and by_env is None and not self.policy_ran:
                self.image_note = NO_RECORD
        except BaseException:
            self.delete()
            raise
        leftovers.held.add(self.id)

    def _create(self, lifetime_s: int, egress: Sequence[str]) -> None:
        """Ask E2B for the sandbox, to be kept for *lifetime_s* seconds. For one that boots from the
        policy's machine, E2B is asked again while it finds no place for it, for
        :data:`~deepgym.sandboxes.e2b.contact.UNREACHABLE_S` seconds."""
        begun = time.monotonic()
        # One from the policy's machine may be late through the policy.
        with making_a_sandbox(self._works if self.policy_ran else None):
            while True:
                try:
                    return self._ask(lifetime_s, egress)
                except SandboxUnreachableError as exc:
                    late = time.monotonic() - begun >= UNREACHABLE_S
                    if late or not self.policy_ran or _NO_PLACE not in str(exc):
                        raise
                    logger.warning('%s. E2B is asked again', exc)
                time.sleep(_AGAIN_S)

    def _ask(self, lifetime_s: int, egress: Sequence[str]) -> None:
        """Ask E2B for the sandbox once."""
        self.lifetime_s = lifetime_s
        self._expires_at = time.monotonic() + lifetime_s
        with provider_api('e2b'):
            self._sandbox = E2BClient.create(
                template=self._template,
                metadata=leftovers.asked(),
                timeout=lifetime_s,
                request_timeout=_CREATE_S,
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
            SandboxDiedError: If the sandbox stopped running during the command, or is measured
                to be broken (:class:`~deepgym.exceptions.SandboxUnresponsiveError`).
            SandboxExpiredError: If E2B retired it at the end of its lifetime (see
                :func:`~deepgym.sandboxes.protocol.stopped_error`).
            SandboxError: If E2B lost the command and can't say how it ended, gave no news
                of it for :data:`~deepgym.sandboxes.e2b.contact.UNREACHABLE_S` seconds,
                or its copies are incomplete; chained to E2B's error, so no verdict.
        """
        program = program_call(command, timeout)
        image = {k: v for k, v in self._image_env.items() if k not in (env or {})}
        if image:  # not for the shell around it, which is DeepGym's own
            program = f'/usr/bin/env -- {shlex.join(map("=".join, image.items()))} {program}'
        return self._run(program, timeout, cwd=cwd, envs=env)

    def _run(
        self,
        program: str,
        timeout: float | None,
        *,
        cwd: str | None = None,
        envs: Mapping[str, str] | None = None,
    ) -> ExecResult:
        """Run *program*, one program call, as :meth:`exec` runs a command's."""
        wait_s = self.lifetime_s  # no command runs longer
        if timeout:
            wait_s = min(timeout + _WAIT_GRACE_S, wait_s)
        policys = self.policy_next  # for this one: it can be set while one of ours still runs
        on_start, self.on_start = self.on_start, None

        def started() -> None:
            self.policy_ran = self.policy_ran or policys
            if on_start:
                on_start()

        record = new_record()
        with self._spent_lock:
            spent, self._spent = self._spent, []
        with self._contact() as contact:
            contact.on_start = started
            try:
                return run(
                    contact,
                    wrapped(program, record, spent),
                    record,
                    cwd=cwd,
                    envs=envs,
                    timeout=timeout or None,
                    wait_s=wait_s,
                    last=self._expires_at,
                )
            finally:
                with self._spent_lock:
                    self._spent.append(record)

    @contextmanager
    def _contact(self) -> Iterator[Contact]:
        """E2B's news of a command, a file or a snapshot. What E2B reports gets its meaning here: a
        sandbox that stopped (see :meth:`_stopped`), or one that is measured to be broken, which is
        a failure without a verdict until something of the policy has run in it. One that was
        measured to give no answer at all is not asked again. Before something of the policy has run
        it is not measured, as that changes no verdict, and once it had its time it has to answer a
        question first."""

        def works() -> bool:
            return self.policy_ran and self._works()

        contact = Contact(self._sandbox, self.id, works=self._works and works, daemon=self._daemon)
        try:
            if silent := self._silent:  # read once, as another thread may change it
                if not (isinstance(silent, OverdueError) and contact.answers()):
                    raise type(silent)(str(silent)) from silent.__cause__
                self._silent = None
                if not self.policy_ran:  # another daemon by now is not the policy's doing
                    self._daemon = contact.renew(contact.named)
            with E2B_SANDBOXES.at_work():
                yield contact
        # It subclasses TimeoutException, but means the sandbox stopped.
        except SandboxNotRunningException as exc:
            raise self._stopped(exc) from exc
        except OverdueError as exc:
            if not self.policy_ran:
                self._silent = exc
            raise
        except SandboxUnresponsiveError as exc:
            if contact.silent:
                self._silent = exc
            if self.policy_ran:
                raise
            raise SandboxError(str(exc)) from exc.__cause__

    def upload(self, content: bytes, path: str) -> None:
        """Write *content* to *path* as root (E2B creates parent directories).

        Raises:
            SandboxDiedError: If the sandbox has stopped running, or is measured to be broken
                (:class:`~deepgym.exceptions.SandboxUnresponsiveError`).
            SandboxExpiredError: If E2B retired it at the end of its lifetime.
        """
        write = self._sandbox.files.write
        self._twice(
            lambda: write(path, content, user='root', request_timeout=REQUEST_S), 'E2B lost a file'
        )

    def upload_together(self, files: Sequence[File]) -> bool:
        """Write *files* in one request, with the same care as :meth:`upload`. Return whether E2B
        took them.

        Raises:
            SandboxError: As :meth:`upload`, if the sandbox is why E2B did not.
        """
        entries = [{'path': path, 'data': content} for content, path in files]

        def write() -> None:
            try:
                self._sandbox.files.write_files(entries, user='root', request_timeout=REQUEST_S)
            except httpx.TimeoutException as exc:  # not again: alone, each has as much time
                raise SandboxTimeoutError(f'no answer in {REQUEST_S} s') from exc

        try:
            self._twice(write, 'E2B lost some files')
        except SandboxError:
            raise
        except Exception as exc:
            logger.warning('E2B did not take several files at once, so each goes alone: %s', exc)
            return False
        return True

    def _twice(self, call: Callable[[], _T], what: str) -> _T:
        """What *call* gives, which the sandbox may get twice. If E2B loses it, it is made once
        more when the sandbox answers again (see :class:`~deepgym.sandboxes.e2b.contact.Contact`).

        Raises:
            SandboxUnresponsiveError: If E2B loses that too and another daemon answers then.
        """
        with self._contact() as contact:
            try:
                return call()
            except Exception as exc:
                if self._silent or (lost := contact.lost(exc)) is None:
                    raise
            contact.lose(lost, what)
            self._daemon = contact.renew(contact.daemon())
            try:
                return call()
            except Exception as exc:
                if self._silent or (lost := contact.lost(exc)) is None:
                    raise
            contact.lose(lost, what)
            if contact.replaced():
                said = f'{what} twice, and its daemon in sandbox {self.id} is another now'
                raise SandboxUnresponsiveError(f'{said}: {lost}') from lost
            raise lost

    def _stopped(self, exc: SandboxNotRunningException) -> SandboxError:
        """Return what E2B reporting the sandbox stopped (*exc*) means."""
        return stopped_error(f'E2B sandbox {self.id} stopped running: {exc}', self._expires_at)

    @contextmanager
    def snapshot(self) -> Iterator[str]:
        """Keep the stopped agent's state only until its fresh grader finishes."""
        name = f'deepgym-{uuid4().hex}'

        def take() -> SnapshotInfo:
            with provider_api('e2b'):
                return self._sandbox.create_snapshot(
                    name=name, mode=E2B_SNAPSHOT_MODE, request_timeout=REQUEST_S
                )

        try:
            saved = self._twice(take, 'E2B lost a snapshot')
        except BaseException:
            leftovers.delete_snapshot(name)  # E2B may have made it, and lost only the answer
            raise
        if self.policy_ran:
            _POLICY_SNAPSHOTS.add(saved.snapshot_id)
        try:
            yield saved.snapshot_id
        finally:
            _POLICY_SNAPSHOTS.discard(saved.snapshot_id)
            # and preserve the grade or original exception
            leftovers.delete_snapshot(saved.snapshot_id)

    def delete(self) -> bool:
        """Kill the sandbox; errors are logged. Return False if E2B reported a failure. It is tried
        again when Python ends then (see :mod:`~deepgym.sandboxes.e2b.leftovers`).

        E2B's kill answers False, without raising, for a sandbox that is already gone.
        """
        leftovers.held.discard(self.id)
        try:
            self._sandbox.kill(request_timeout=REQUEST_S)
        except Exception:
            logger.warning('Failed to delete e2b sandbox %s', self.id)
            return False
        finally:
            E2B_SANDBOXES.ended(self)
        open_now.discard(self)
        return True
