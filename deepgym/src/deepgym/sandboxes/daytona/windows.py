"""Daytona's Windows sandboxes (sandbox class ``windows``), for Windows desktop sessions.

:class:`WindowsSandbox` is a :class:`~deepgym.sandboxes.daytona.DaytonaSandbox`, created,
kept alive and deleted the same way, whose commands are Windows PowerShell 5.1 scripts run
as SYSTEM, the account Daytona's Windows daemon runs them as; uploads and downloads read and
write as SYSTEM too. :meth:`WindowsSandbox.run_in_desktop` runs a script in the desktop
user's own session instead, where the apps it starts show on the screen.

Each session boots a fresh sandbox from its environment's snapshot. Daytona snapshots a
Windows VM only while it is stopped:
:func:`~deepgym.sandboxes.daytona.windows_snapshot.save_snapshot` stops it first.
"""

from __future__ import annotations

import base64
import logging
import math
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, TypeVar
from uuid import uuid4

from deepgym.error_text import error_text
from deepgym.exceptions import SandboxError
from deepgym.sandboxes.daytona.sandbox import _WAIT_GRACE_S, DaytonaSandbox, is_timeout
from deepgym.sandboxes.protocol import ExecResult, SandboxTimeoutError

if TYPE_CHECKING:
    from collections.abc import Mapping

logger = logging.getLogger(__name__)

_T = TypeVar('_T')

HARNESS_DIR = 'C:\\deepgym-harness'
"""Where the scripts run in the desktop session, their output and other harness files go."""

_POWERSHELL = 'powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass'
# Daytona's Windows daemon runs a command line through cmd.exe, which takes 8191 characters.
_COMMAND_LINE_MAX = 8191
# Opens every command: stop at the first error and print it as text (not as PowerShell's XML
# records), UTF-8 output, as Daytona decodes it, and no progress records.
_PRELUDE = """$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
trap { "error: $_"; exit 1 }
"""
# Opens every script run in the desktop session: UTF-8 output and no progress records.
_DESKTOP_PRELUDE = """$ProgressPreference = 'SilentlyContinue'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
"""
# Daytona's toolbox drops a Windows sandbox's request now and then, most of all the one in
# flight about 12 s after boot, which its proxy answers with a 502 some 30 s later (measured
# 2026-10-19). A request dropped that way (a 502 or 503, or a connection that broke) is sent
# again every _RETRY_EVERY_S, for up to _RETRY_S; past that the failure stands.
_RETRY_S = 300.0
_RETRY_EVERY_S = 5.0
# How long one wait for a desktop task lasts in the sandbox before the host asks again.
_POLL_S = 15
# Starts the line that says how a desktop task stands, so no other output passes for it.
_TASK_STATUS = 'deepgym-task'

DESKTOP_USER = """$user = (Get-CimInstance Win32_ComputerSystem).UserName
if (-not $user) { 'nobody is logged on to the desktop'; exit 1 }
"""
"""Sets ``$user`` to the account logged on to the desktop, or exits 1."""

# Starts {base}.ps1 as the desktop user, elevated, in its session, as a scheduled task with no
# time limit (the default stops one after 72 hours) at the priority of an interactive app (the
# default, 7, is below normal, and what the task starts inherits it). Its console is hidden, so
# no window lands in front of the app. Started once: a start sent again finds it started, and
# its runner records that it started before it runs, and the exit code last.
_START_TASK = """$base = {base}
if (Test-Path -LiteralPath "$base.started") {{ exit 0 }}
Set-Content -LiteralPath "$base.cmd" -Encoding Ascii -Value @(
  '@echo off',
  "if exist `"$base.started`" exit /b 0",
  "echo.>`"$base.started`"",
  "{powershell} -WindowStyle Hidden -File `"$base.ps1`" >`"$base.out`" 2>&1",
  ">`"$base.part`" echo %ERRORLEVEL%",
  "move /y `"$base.part`" `"$base.exit`" >nul"
)
$action = New-ScheduledTaskAction -Execute 'cmd.exe' -Argument "/d /c `"$base.cmd`""
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Highest
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -Priority 4
Register-ScheduledTask -TaskName {task} -Action $action -Principal $principal `
  -Settings $settings -Force | Out-Null
Start-ScheduledTask -TaskName {task}
"""
# Waits up to {wait} s for the task to end; prints how it stands, then what it printed.
_POLL_TASK = """$base = {base}
$until = (Get-Date).AddSeconds({wait})
while (-not (Test-Path -LiteralPath "$base.exit") -and (Get-Date) -lt $until) {{
  Start-Sleep -Milliseconds 250
}}
if (-not (Test-Path -LiteralPath "$base.exit")) {{ '{status} running'; exit 0 }}
try {{ Unregister-ScheduledTask -TaskName {task} -Confirm:$false }} catch {{ }}
'{status} exit ' + (Get-Content -LiteralPath "$base.exit" -Raw).Trim()
if (Test-Path -LiteralPath "$base.out") {{
  Get-Content -LiteralPath "$base.out" -Raw -Encoding UTF8
}}
"""
# Stops a task that ran out of time, and the PowerShell its runner started, which stopping the
# task leaves running; prints what it printed so far.
_STOP_TASK = """$base = {base}
try {{ Stop-ScheduledTask -TaskName {task} }} catch {{ }}
try {{ Unregister-ScheduledTask -TaskName {task} -Confirm:$false }} catch {{ }}
Get-CimInstance Win32_Process -Filter "Name = 'powershell.exe'" |
  Where-Object {{ "$($_.CommandLine)".Contains("$base.ps1") }} |
  ForEach-Object {{ Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }}
if (Test-Path -LiteralPath "$base.out") {{
  Get-Content -LiteralPath "$base.out" -Raw -Encoding UTF8
}}
"""


def powershell_string(text: str) -> str:
    """Return *text* as a PowerShell single-quoted string, which expands nothing. PowerShell
    ends one at a typographic single quote too, so each of those is doubled as well."""
    for quote in "'\u2018\u2019\u201a\u201b":
        text = text.replace(quote, quote * 2)
    return f"'{text}'"


def _command_line(script: str) -> str:
    """Return the command line that runs PowerShell *script*, after :data:`_PRELUDE`.

    Raises:
        ValueError: If it is longer than cmd.exe takes; run a long script from a file.
    """
    encoded = base64.b64encode((_PRELUDE + script).encode('utf-16-le')).decode('ascii')
    line = f'{_POWERSHELL} -EncodedCommand {encoded}'
    if len(line) > _COMMAND_LINE_MAX:
        raise ValueError(f'A {len(line)}-character command line is over {_COMMAND_LINE_MAX}')
    return line


def _timed_out(exc: Exception) -> bool:
    """Whether Daytona stopped waiting for a request: its daemon's exec deadline or its
    client's connect or read deadline."""
    from daytona import DaytonaConnectionTimeoutError

    return is_timeout(exc) or isinstance(exc, DaytonaConnectionTimeoutError)


def _dropped(exc: Exception) -> bool:
    """Whether Daytona dropped a request before answering it: its proxy's 502 or 503, or a
    connection that broke. A timeout is not one (see :func:`_timed_out`)."""
    from daytona import DaytonaConnectionError

    if _timed_out(exc):
        return False
    return isinstance(exc, DaytonaConnectionError) or getattr(exc, 'status_code', None) in (
        502,
        503,
    )


class DownloadLimitError(SandboxError):
    """Raise when a file read from a Windows sandbox is over the byte limit its caller set."""


class WindowsSandbox(DaytonaSandbox):
    """A Daytona Windows sandbox, deleted by :meth:`delete`.

    ``exec`` runs PowerShell as SYSTEM and ``upload`` writes as SYSTEM, Windows' root.
    Daytona's Windows daemon enforces no deadline and ignores a command's environment
    (measured 2026-10-19), so a command that outruns its timeout raises and may still run.
    ``exec``, ``upload`` and ``download`` send a request Daytona dropped again (see
    ``_RETRY_S``), so a command must be safe to run twice; the computer-use calls of
    :class:`~deepgym.sandboxes.daytona.windows_desktop.WindowsDesktop` are sent once.
    """

    # Windows commands already run as SYSTEM: nothing to stage, no sudo. The probe makes the
    # harness folder that run_in_desktop and the capture write to.
    _root_probe = f"New-Item -ItemType Directory -Force -Path '{HARNESS_DIR}' | Out-Null\n'root'"

    def exec(
        self,
        command: str,
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> ExecResult:
        """Run PowerShell *command* as SYSTEM, from *cwd* if given.

        Raises:
            SandboxError: If *env* is given, which Daytona's Windows daemon would ignore.
            SandboxTimeoutError: If Daytona stopped waiting once *timeout* seconds had passed;
                one that stops sooner (a connect timeout) is the transport's, raised as is.
            SandboxDiedError: If the sandbox stopped during the command.
        """
        if env:
            raise SandboxError("Daytona's Windows daemon ignores a command's environment")
        if cwd is not None:
            command = f'Set-Location -LiteralPath {powershell_string(cwd)}\n{command}'
        line = _command_line(command)
        wait = math.ceil(timeout + _WAIT_GRACE_S) if timeout else None
        start = time.monotonic()
        try:
            response = self._retried(lambda: self._sandbox.process.exec(line, timeout=wait))
        except Exception as exc:
            if timeout and _timed_out(exc) and time.monotonic() - start >= timeout:
                raise SandboxTimeoutError(f'command exceeded {timeout}s') from exc
            self._raise_if_stopped(exc)
            raise
        return ExecResult(response.exit_code, response.result)

    def upload(self, content: bytes, path: str) -> None:
        """Write *content* to the Windows *path* as SYSTEM.

        Raises:
            SandboxDiedError: If the sandbox has stopped.
        """
        try:
            self._retried(lambda: self._sandbox.fs.upload_file(content, path))
        except Exception as exc:
            self._raise_if_stopped(exc)
            raise

    def download(self, path: str, limit: int) -> bytes:
        """Return the file at the Windows *path*, read as SYSTEM and held in memory.

        Raises:
            DownloadLimitError: If it is over *limit* bytes; reading stops there.
            SandboxDiedError: If the sandbox has stopped.
        """

        def read() -> bytes:
            data = bytearray()
            for chunk in self._sandbox.fs.download_file_stream(path):
                data += chunk
                if len(data) > limit:
                    raise DownloadLimitError(f'{path} is over {limit} bytes')
            return bytes(data)

        try:
            return self._retried(read)
        except SandboxError:
            raise
        except Exception as exc:
            self._raise_if_stopped(exc)
            raise

    def run_in_desktop(self, script: str, timeout: float) -> ExecResult:
        """Run PowerShell *script* as the desktop user, elevated, in its session, where the
        apps it starts show on the screen and keep running after it ends; return its exit
        code and what it printed, stdout and stderr together.

        It runs from a file as a scheduled task, so it outlives any one request, and the host
        waits for it with requests of ``_POLL_S`` seconds or less.

        Raises:
            SandboxError: If nobody is logged on to the desktop or the task can't be run.
            SandboxTimeoutError: If it outruns *timeout* seconds; its task is stopped then.
        """
        key = uuid4().hex
        base = powershell_string(f'{HARNESS_DIR}\\{key}')
        task = powershell_string(f'deepgym-{key}')
        self.upload((_DESKTOP_PRELUDE + script).encode('utf-8-sig'), f'{HARNESS_DIR}\\{key}.ps1')
        start = _START_TASK.format(base=base, task=task, powershell=_POWERSHELL)
        started = self.exec(DESKTOP_USER + start, timeout=60)
        if started.exit_code:
            raise SandboxError(f'Could not start a task in the desktop session: {started.output}')
        deadline = time.monotonic() + timeout
        while (left := deadline - time.monotonic()) > 0:
            wait = math.ceil(min(left, _POLL_S))
            poll = _POLL_TASK.format(base=base, task=task, wait=wait, status=_TASK_STATUS)
            polled = self.exec(poll, timeout=wait)
            before, marker, after = polled.output.replace('\r\n', '\n').partition(_TASK_STATUS)
            status, _, output = after.partition('\n')
            code = status.strip().removeprefix('exit ')
            whole = code.removeprefix('-').isdigit()
            if polled.exit_code or not marker or code != 'running' and not whole:
                raise SandboxError(f'Could not wait for a desktop task: {polled.output}')
            if code != 'running':
                return ExecResult(int(code), output)
        stopped = self.exec(_STOP_TASK.format(base=base, task=task), timeout=60)
        raise SandboxTimeoutError(f'The desktop task exceeded {timeout}s', stopped.output)

    def _retried(self, call: Callable[[], _T]) -> _T:
        """Return ``call()``, made again while Daytona drops it (see ``_RETRY_S``)."""
        give_up = time.monotonic() + _RETRY_S
        while True:
            try:
                return call()
            except Exception as exc:
                if not _dropped(exc) or time.monotonic() > give_up:
                    raise
                logger.warning(
                    'Sending a request to sandbox %s again: %s', self.id, error_text(exc)
                )
                time.sleep(_RETRY_EVERY_S)
