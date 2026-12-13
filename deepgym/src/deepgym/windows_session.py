"""Live sessions on a Daytona Windows desktop (``os='windows'``): see :class:`WindowsBackend`."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import PureWindowsPath
from typing import TYPE_CHECKING

from deepgym.exceptions import ActionError, AgentReachableError, SandboxError
from deepgym.models import MultiTurnEnvironment
from deepgym.sandboxes.daytona.sandbox import DaytonaSandbox
from deepgym.sandboxes.daytona.windows import DownloadLimitError, powershell_string
from deepgym.session import (
    _MAX_ARCHIVE_BYTES,
    _TRANSFER_TIMEOUT_S,
    GraderSetupError,
    SandboxBackend,
    VerifierOutput,
    VerifierUploadError,
    _checked,
    graders_own,
)
from deepgym.windows_scripts import (
    ARCHIVE,
    PACK,
    PREPARE,
    REACH_OUTSIDE,
    RELOAD_ENVIRONMENT,
    STOP_ACCOUNTS,
    STOP_S,
    USER_TEMP,
    WORKDIR,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from daytona import Daytona

    from deepgym.models import Action
    from deepgym.sandboxes import ExecResult, SandboxImage
    from deepgym.sandboxes.daytona.windows import WindowsSandbox
    from deepgym.sandboxes.daytona.windows_desktop import WindowsDesktop

# The verifier's sandbox: Daytona's default Linux snapshot, offline, set up as a Linux session's.
_GRADER = MultiTurnEnvironment(task='Grade the work directory of a Windows session')

# What the grader unpacks, files and bytes (see deepgym.workdir_unpack, which
# SandboxBackend.restore_workdir runs). Its disk and inodes are finite, and a desktop task's work
# folder is far smaller: gzip shrinks documents and app files 2 to 4 times, so the packed
# bound unpacks under 1 GiB, and such a folder holds hundreds of files, not 100,000. Only an
# archive built to fill the grader passes either, and the capture is then a truncated 0.
_UNPACK_LIMITS = (100_000, 4 * _MAX_ARCHIVE_BYTES)


class CaptureError(VerifierUploadError, AgentReachableError):
    """Raise, chained to what failed, when a Windows session can't stop the agent, or capture
    its work directory and restore it for the verifier. As any failure to hand a verifier its
    input (see :class:`VerifierUploadError`), it is ours before the agent acts: no verdict.
    After, it is the agent's judged 0, ``truncated`` past a bound on the archive, and a
    provider failure under it is ``capture_provider_failure`` (see
    :class:`AgentReachableError`). The grader's own failures are no CaptureError."""

    kind = 'capture_provider_failure'


@contextmanager
def _reachable() -> Iterator[None]:
    """Raise what fails in a desktop call as an :class:`AgentReachableError` chained to it: the
    agent may have made it fail. An action the desktop rejects stays an ActionError."""
    try:
        yield
    except ActionError:
        raise
    except Exception as exc:
        raise AgentReachableError(str(exc)) from exc


class WindowsBackend:
    """Run a session on a Daytona Windows desktop (``os='windows'``): GUI actions in a
    fresh sandbox booted from the environment's snapshot, the final verifier in a fresh Linux
    sandbox as a Linux session runs it. None of it has run on a live Windows sandbox yet;
    it is checked against a stand-in for Daytona only.

    What holds, as on Linux:

    * The final verifier runs as a Linux session's does (:class:`SandboxBackend`): its own
      user, offline, in a sandbox of Daytona's default snapshot, over the work directory
      (``C:\\deepgym``) restored there and the agent's final reply. Nothing of the agent's
      runs in that sandbox, so it can't read, signal or change the verifier or its files.
    * The capture is taken once every process of the Windows sandbox's local accounts, the
      desktop and its apps included, is gone, and it is unpacked only in the grader's sandbox,
      within ``_UNPACK_LIMITS``, never on the host.
    * Each episode gets a fresh sandbox from the environment's snapshot, deleted at close,
      whose network is blocked: a Windows environment can't ask for egress (that needs bash
      or cli), and the session is refused before the agent acts if it can reach outside.

    What Linux guarantees and Windows can't:

    * An unprivileged agent. The desktop runs as the administrator account Daytona's image
      logs on, so setup (run as that user, elevated) and anything the agent starts from the
      desktop can do anything SYSTEM can in the sandbox: reach Daytona's toolbox, which runs
      commands as SYSTEM, and every path the capture uses. A standard desktop user would need
      another account logged on in the image and the toolbox fenced off on loopback; neither
      can be built or checked here without a live Windows sandbox. So once the agent acted
      (``Session._acted``, Linux's rule), a provider failure under a click, key or
      screenshot (``desktop_action_failure``) or the capture (``capture_provider_failure``)
      is its judged 0, where the Linux desktop on Daytona gives it no verdict, and so is one
      under the restore, whose archive is the agent's; an eviction Daytona records, and the
      grader's own failures, stay as on Linux. Stricter than the Linux desktop on Daytona,
      whose agent user can't reach the toolbox: revisit it if the desktop ever runs as a
      standard user. ``deepgym screen`` counts both kinds as unknown, not as a miss.
    * A locked-down desktop: terminals, Run and PowerShell stay one click away.
    * A loopback-only network namespace around the agent: Daytona's ``network_block_all`` is
      the only network boundary. If Daytona keeps it inside the VM, the administrator agent
      can lift it after the check at the start; that was not checked live.
    * A live verifier: it sees the work directory and the reply, not the registry, other
      folders or a running app, and there are no step verifiers. It runs on Linux, so it
      can't use Windows or a Windows app to judge the work.
    * A stop that ends everything the agent started: a service or task it registered (as
      SYSTEM, LOCAL SERVICE or NETWORK SERVICE) survives, and can still change the work
      directory, the archive or tar.exe before the capture comes back.

    ``score()`` stops the agent for good, so call it once, after the last step.
    """

    # No Python runs in the sandbox: os='windows' refuses setup code and code and tool actions.
    python = ''
    sandbox_lifetime_s = None
    desktop_deadlines = True

    def __init__(self, box: WindowsSandbox, desktop: WindowsDesktop, daytona: Daytona) -> None:
        """Make the work directory and check the network is blocked, or delete *box* and
        raise. *daytona* starts the grader's sandbox when the episode is scored.

        Raises:
            SandboxError: If that fails, nobody is logged on to the desktop, or the sandbox
                reaches outside: no verdict, since the agent hasn't acted.
        """
        self._box = box
        self._desktop = desktop
        self._daytona = daytona
        self.sandbox_id = box.id
        self._graded: SandboxBackend | None = None
        self._restored = False
        try:
            _checked('Preparing the Windows session', box.exec(PREPARE, timeout=60))
            _checked('Checking the network is blocked', box.exec(REACH_OUTSIDE, timeout=60))
        except BaseException:
            box.delete()
            raise

    def exec(self, command: str, timeout: int, env: dict[str, str] | None = None) -> ExecResult:
        """Run PowerShell *command* in the work directory as the desktop user, in its session
        (see :meth:`WindowsSandbox.run_in_desktop`): how the setup script runs.

        Raises:
            SandboxError: If *env* is given (Windows commands take none) or the task can't run.
            SandboxTimeoutError: If it outruns *timeout* seconds.
        """
        if env:
            raise SandboxError('Windows sessions take no command environment')
        script = f'Set-Location -LiteralPath {powershell_string(WORKDIR)}\n{command}'
        return self._box.run_in_desktop(script, timeout)

    def exec_input(self, command: str, data: str, timeout: float) -> ExecResult:
        """Refuse: only the tool runner takes input, and Windows sessions have no tools."""
        raise SandboxError('Windows sessions run no tools')

    def write_file(self, path: str, content: bytes) -> None:
        """Write the environment's file *path*, relative to the work directory, as SYSTEM:
        Windows sessions take no file actions, so only the environment's files come here.

        Raises:
            SandboxError: If *path* leaves the work directory, or the write fails.
        """
        relative = PureWindowsPath(path)
        if relative.anchor or '..' in relative.parts:
            raise SandboxError(f'{path!r} is not a path inside {WORKDIR}')
        target = PureWindowsPath(WORKDIR, relative)
        if target.parent != PureWindowsPath(WORKDIR):
            folder = powershell_string(str(target.parent))
            made = self._box.exec(
                f'New-Item -ItemType Directory -Force -Path {folder} | Out-Null', timeout=60
            )
            _checked(f'Making the folder of {path}', made)
        self._box.upload(content, str(target))

    def write_reply(self, content: bytes) -> str:
        """Write the agent's final reply where the verifier reads it (see :meth:`_grader`)."""
        return self._grader().write_reply(content)

    def verify(self, code: str, timeout: int, env: dict[str, str] | None = None) -> VerifierOutput:
        """Run verifier *code* in the grader's sandbox (see :meth:`_grader`).

        Raises:
            CaptureError: If the agent can't be stopped or the work directory handed over.
            TimeoutError: If the verifier exceeds *timeout* seconds.
        """
        return self._grader().verify(code, timeout, env)

    def _grader(self) -> SandboxBackend:
        """Return the Linux sandbox the final verifier runs in, holding the work directory as
        the stopped agent left it. The first call stops the agent, captures the work directory
        (see :meth:`_capture`), starts the sandbox and restores it there.

        Raises:
            CaptureError: If the capture fails, or taking or unpacking the archive does.
            GraderSetupError: If the grader fails on its own, starting, setting itself up or
                on its side of the restore: no verdict, as in Harbor's grading.
        """
        if not self._restored:
            archive = self._capture()
            if self._graded is None:
                with graders_own('Could not start the grader'):
                    self._graded = SandboxBackend(DaytonaSandbox(self._daytona, _GRADER))
            try:
                self._graded.restore_workdir(archive, limits=_UNPACK_LIMITS)
            except GraderSetupError:
                raise
            except Exception as exc:
                bound = isinstance(exc, VerifierUploadError) and exc.truncated
                raise CaptureError(f'Could not restore {WORKDIR}: {exc}', truncated=bound) from exc
            self._restored = True
        return self._graded

    def _capture(self) -> bytes:
        """Stop every process of the sandbox's local accounts, then pack the work directory
        with tar.exe and return the archive (see :mod:`deepgym.windows_scripts`).

        Raises:
            CaptureError: If any of it fails; ``truncated`` if the archive is over
                ``_MAX_ARCHIVE_BYTES``, when packed or when read back.
        """
        try:
            _checked('Stopping the agent', self._box.exec(STOP_ACCOUNTS, timeout=STOP_S + 30))
            packed = self._box.exec(PACK, timeout=_TRANSFER_TIMEOUT_S)
            size = int(_checked('Packing the work directory', packed).split()[-1])
            if size > _MAX_ARCHIVE_BYTES:
                raise CaptureError(
                    f'The work directory packs to {size} bytes, over {_MAX_ARCHIVE_BYTES}',
                    truncated=True,
                )
            return self._box.download(ARCHIVE, _MAX_ARCHIVE_BYTES)
        except CaptureError:
            raise
        except Exception as exc:
            # Over the bound only when read back: something the agent left grew it.
            grown = isinstance(exc, DownloadLimitError)
            failed = f'{type(exc).__name__}: {exc}'
            raise CaptureError(f'Could not capture {WORKDIR}: {failed}', truncated=grown) from exc

    def start_desktop(self) -> None:
        """Start Daytona's computer use on the desktop the image runs, and give the desktop
        user's apps its own TEMP folder (see :data:`~deepgym.windows_scripts.USER_TEMP`).

        Raises:
            SandboxError: If either fails.
        """
        self._desktop.start_computer_use()
        pointed = self._box.exec(USER_TEMP, timeout=60)
        _checked("Pointing the desktop user's TEMP at its folder", pointed)
        reloaded = self._box.run_in_desktop(RELOAD_ENVIRONMENT, 60)
        _checked('Reloading the desktop environment', reloaded)

    def act(self, action: Action, *, timeout: float | None = None) -> None:
        """Apply a GUI action (see :class:`WindowsDesktop`).

        Raises:
            AgentReachableError: If it fails, but for the desktop rejecting it.
        """
        with _reachable():
            self._desktop.act(action, timeout=timeout)

    def screenshot(self, *, timeout: float | None = None) -> str:
        """Return the screen as a base64 PNG.

        Raises:
            AgentReachableError: If it fails.
        """
        with _reachable():
            return self._desktop.screenshot(timeout=timeout)

    def booted_image(self) -> SandboxImage:
        """Return the snapshot the sandbox booted, as Daytona reports it."""
        return self._box.booted_image()

    def close(self) -> None:
        """Delete the Windows sandbox, then the grader's if one was started.

        Raises:
            SandboxError: If Daytona reports a delete failed; that sandbox may still exist.
        """
        windows_deleted = self._box.delete()
        try:
            if self._graded is not None:
                self._graded.close()
        finally:
            if windows_deleted is False:
                raise SandboxError(f'Could not delete sandbox {self.sandbox_id}')
