"""What a sandbox provider implements so DeepGym's judge and shell sessions can run on it.

A sandbox is one throwaway Linux machine. ``exec`` runs a shell command as root,
because the judge creates its own unprivileged users inside (see
:data:`deepgym.judge.SANDBOX_SETUP`), and ``upload`` writes a file as root.
Judges and isolated sessions drop to those users. Harbor VM mode can run as root.

``exec`` starts ``/bin/sh`` by absolute path, so the image's PATH, which may include
folders the agent writes, never picks the shell that runs as root. Commands that run as
root and must not trust the image's environment wrap themselves in
:data:`TRUSTED_PATH` (see :func:`deepgym.session.trusted`).

``network_blocked`` says the provider itself stops all egress. When it doesn't,
DeepGym puts untrusted code in its own offline network namespace instead, and
refuses to run if the sandbox can't make one.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, NamedTuple, Protocol

from deepgym.exceptions import SandboxDiedError, SandboxError, SandboxExpiredError, TimeoutError
from deepgym.sandboxes.uploads import File

TRUSTED_PATH = '/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin'
"""Root-owned system folders only; no agent work directory may hold or sit in them."""

E2B_SNAPSHOT_MODE: Literal['full'] = 'full'
"""Resume memory and disk together so VM services survive the transfer."""

E2B_LIFETIME_S = 24 * 3600
"""The lifetime asked for: E2B deletes a sandbox this long after creation even if delete()
never runs. 24 hours is the longest E2B keeps one running on a Pro plan (its Sandbox.create
docs), so a long run is not cut short by a limit of ours."""

MODAL_LIFETIME_S = 24 * 3600
"""Modal deletes a sandbox this long after creation even if delete() never runs. 24 hours is
the longest lifetime Modal accepts (https://modal.com/docs/guide/sandboxes), so a long run
is not cut short by a limit of ours."""

LIFETIMES_S: Mapping[str, int] = {'e2b': E2B_LIFETIME_S, 'modal': MODAL_LIFETIME_S}
"""The lifetime each provider that sets one asks for, readable without the provider's SDK.
Apple container, Docker and Daytona set none."""

STDERR_MARK = 'deepgym-stderr-'
"""How the last line begins of what a command prints whose stderr is told apart (see
:func:`deepgym.sandbox.wrap_stderr`)."""

TIMEOUT_EXIT_CODES = frozenset({124, 137})
"""Exit codes of coreutils ``timeout``: 124 after SIGTERM, 137 after the follow-up SIGKILL."""


class ExecResult(NamedTuple):
    """Exit code and combined stdout/stderr of a shell command."""

    exit_code: int
    output: str


@dataclass(frozen=True)
class SandboxResources:
    """CPU count and memory in MiB a task requests, or the provider default for either."""

    cpus: int | None = None
    memory_mb: int | None = None

    def __str__(self) -> str:
        return f'{self.cpus or "default"} vCPU, {self.memory_mb or "default"} MiB'


class SandboxImage(NamedTuple):
    """The image a sandbox booted, as its provider reports it."""

    name: str | None
    """Its tag, or the snapshot or template name; None if the provider names none."""

    digest: str | None
    """Content digest (``sha256:...``) the provider resolved it to."""

    unavailable: str | None
    """Why there is no digest."""


class SandboxTimeoutError(TimeoutError):
    """Raised when a sandbox command outruns its timeout.

    Args:
        message: What happened.
        output: What the command printed first, where the provider returns it, else ''.
    """

    def __init__(self, message: str, output: str = '') -> None:
        super().__init__(message)
        self.output = output


def stopped_error(message: str, expires_at: float, output: str = '') -> SandboxError:
    """Return the error for a sandbox its provider reports stopped.

    From *expires_at* on (``time.monotonic()``, taken before the sandbox was created, so
    never after the provider's own deadline), the provider retired it at the end of its
    lifetime, whatever ran in it: :class:`~deepgym.exceptions.SandboxExpiredError`. Before
    then something in it stopped it: :class:`SandboxDiedError`.

    Args:
        message: What happened.
        expires_at: When the provider's lifetime for the sandbox runs out.
        output: What the command printed first, for :class:`SandboxDiedError`.
    """
    if time.monotonic() >= expires_at:
        return SandboxExpiredError(f'{message} (its provider lifetime was up)')
    return SandboxDiedError(message, output)


class Sandbox(Protocol):
    """A running sandbox, deleted by :meth:`delete`."""

    id: str
    network_blocked: bool
    lifetime_s: int | None
    """How many seconds after its creation the provider retires the sandbox, whatever runs
    in it; None if the provider sets no such lifetime or it is not known. A session reads a
    sandbox class that leaves the attribute out as None."""

    image_note: str | None
    """What the result of tests that did not pass says of the image, or None. A sandbox class can
    leave the attribute out."""

    own_disk: bool
    """Whether its disk is its own, so that only what runs in it can fill it. A session reads a
    sandbox class that leaves the attribute out as one that shares its disk."""

    set_by_env: Mapping[str, str] | None
    """What the image sets with ENV, or None if its commands get nothing else of the image. E2B's
    also get what the start files of a login shell set. A sandbox class can leave the attribute
    out."""

    policy_next: bool
    """Set to True by whoever sends the next command, if it is the policy's or may run what the
    policy left there. Once a command has started after that, :attr:`policy_ran` is True."""

    policy_ran: bool
    """Whether something of the policy has run in it. Until then a sandbox that is measured to be
    broken is no doing of the policy's (see
    :class:`~deepgym.exceptions.SandboxUnresponsiveError`). E2B's alone reads the two."""

    cleared: Mapping[str, str]
    """Set by a session to the image's variables, each emptied, as its commands get them. An
    :meth:`upload` gives them to the program that it starts in the sandbox, if it starts one."""

    def booted_image(self) -> SandboxImage:
        """Return the image the sandbox booted and its digest; never raises.

        A provider that can't say gives the reason in ``unavailable`` instead of a guess.
        """
        ...

    def exec(
        self,
        command: str,
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout: int | None = None,
    ) -> ExecResult:
        """Run *command* with ``/bin/sh -c`` as root, in the image's environment.

        Raises:
            SandboxTimeoutError: If the command outruns *timeout* seconds.
            SandboxDiedError: If the sandbox itself stopped during the command.
        """
        ...

    def upload(self, content: bytes, path: str) -> None:
        """Write *content* to the absolute *path* as root, creating parent directories.

        Raises:
            SandboxDiedError: If the sandbox itself has stopped.
        """
        ...

    def upload_together(self, files: Sequence[File]) -> bool:
        """Write *files* as :meth:`upload` writes each of them, but in one go. A sandbox class can
        leave the method out (see :func:`~deepgym.sandboxes.uploads.upload_all`).

        Returns:
            Whether all of them are there. If not, some may be.

        Raises:
            SandboxDiedError: If the sandbox itself has stopped.
        """
        ...

    def delete(self) -> bool:
        """Stop and remove the sandbox; never raises.

        Returns:
            False if the provider reported a failure, so the sandbox may still exist; True
            once it is gone, including when it was gone already.
        """
        ...
