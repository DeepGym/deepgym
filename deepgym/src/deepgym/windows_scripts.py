"""The PowerShell a Windows session runs in its sandbox (see
:class:`~deepgym.windows_session.WindowsBackend`): each script either succeeds or exits 1
with why, as every command the sandbox runs does (see
:meth:`~deepgym.sandboxes.daytona.windows.WindowsSandbox.exec`)."""

from deepgym.sandboxes.daytona.windows import DESKTOP_USER, HARNESS_DIR

WORKDIR = 'C:\\deepgym'
"""The work directory: the environment's files go there, and the verifier reads it."""

ARCHIVE = f'{HARNESS_DIR}\\capture.tgz'
"""Where :data:`PACK` leaves the work directory's archive."""

STOP_S = 60
"""Seconds stopping the agent may take (a logoff ends a session's processes in under one,
measured 2026-10-19); a process still running after it fails the stop."""

PREPARE = f"""{DESKTOP_USER}New-Item -ItemType Directory -Force -Path '{WORKDIR}' | Out-Null
icacls '{WORKDIR}' /grant "${{user}}:(OI)(CI)M" | Out-Null
if ($LASTEXITCODE) {{ "icacls exited $LASTEXITCODE"; exit 1 }}
"""
"""Makes the work directory and lets the desktop user change it even unelevated: the image's
default lets a standard user only read what SYSTEM writes there."""

EGRESS_WAIT_S = 5
"""Seconds :data:`REACH_OUTSIDE` waits for a connection: an open route connects in well under
one, and Windows sends a lost SYN again after 3; a blocked route never answers."""

REACH_OUTSIDE = f"""$attempts = foreach ($target in '1.1.1.1', '8.8.8.8') {{
  $client = [Net.Sockets.TcpClient]::new()
  $task = $client.ConnectAsync($target, 443)
  [pscustomobject]@{{ Target = $target; Client = $client; Task = $task }}
}}
$deadline = (Get-Date).AddSeconds({EGRESS_WAIT_S})
while ((Get-Date) -lt $deadline -and ($attempts.Task | Where-Object {{ -not $_.IsCompleted }})) {{
  Start-Sleep -Milliseconds 100
}}
$reached = @($attempts | Where-Object {{ $_.Client.Connected }} | ForEach-Object Target)
$attempts.Client | ForEach-Object {{ $_.Dispose() }}
if ($reached.Count) {{ "reached $($reached -join ', ') with the network blocked"; exit 1 }}
'blocked'
"""
"""Tries two public addresses at once, by address so a blocked DNS alone can't pass for a
blocked network, and exits 1 if either connects. A Windows sandbox always asks for no network
(egress needs bash or cli), so a session whose sandbox reaches outside is refused before the
agent acts."""

USER_TEMP = f"""{DESKTOP_USER}$account = [Security.Principal.NTAccount]$user
$sid = $account.Translate([Security.Principal.SecurityIdentifier]).Value
$folder = (Get-CimInstance Win32_UserProfile -Filter "SID='$sid'").LocalPath
$temp = Join-Path $folder 'AppData\\Local\\Temp'
New-Item -ItemType Directory -Force -Path $temp | Out-Null
foreach ($name in 'TEMP', 'TMP') {{
  Set-ItemProperty "Registry::HKEY_USERS\\$sid\\Environment" -Name $name -Value $temp `
    -Type ExpandString
}}
"""
"""Points the desktop user's TEMP and TMP at its own folder. The image points them at SYSTEM's,
which an app the agent starts unelevated can't write (measured 2026-10-19: an installer failed).
:data:`RELOAD_ENVIRONMENT` then has Explorer, which keeps the environment it started with,
read them again; restarting Explorer does not, since winlogon restarts it with the old one."""

RELOAD_ENVIRONMENT = """$ErrorActionPreference = 'Stop'
Add-Type -Namespace DeepGym -Name Environment -MemberDefinition @'
[DllImport("user32.dll", CharSet = CharSet.Unicode)]
public static extern IntPtr SendMessageTimeout(IntPtr window, uint message, UIntPtr wParam,
  string lParam, uint flags, uint timeout, out UIntPtr result);
'@
$result = [UIntPtr]::Zero
[void][DeepGym.Environment]::SendMessageTimeout([IntPtr]0xffff, 0x1A, [UIntPtr]::Zero,
  'Environment', 2, 5000, [ref]$result)
"""
"""Run in the desktop session: tells Explorer the environment changed (``WM_SETTINGCHANGE``)."""

STOP_ACCOUNTS = f"""$names = Get-LocalUser | ForEach-Object Name
$accounts = @($names | ForEach-Object {{ "$env:COMPUTERNAME\\$_" }})
function Left {{
  @(Get-Process -IncludeUserName | Where-Object {{ $accounts -contains $_.UserName }})
}}
Get-LocalUser | Where-Object Enabled | Disable-LocalUser
$sessions = Left | Where-Object SessionId -ne 0 | Select-Object -ExpandProperty SessionId -Unique
foreach ($id in @($sessions)) {{ logoff.exe $id }}
$deadline = (Get-Date).AddSeconds({STOP_S})
while (($left = Left).Count -and (Get-Date) -lt $deadline) {{
  $left | Stop-Process -Force -ErrorAction SilentlyContinue
  Start-Sleep -Milliseconds 500
}}
if ($left.Count) {{
  'still running: ' + (($left | ForEach-Object {{ "$($_.Id) $($_.ProcessName)" }}) -join ', ')
  exit 1
}}
"""
"""Stops the agent for good, as SYSTEM. Every local account is disabled first, so nothing starts
as one again (a task the agent registered included); each session one is logged on to is
logged off, which ends its processes; then whatever a local account still runs elsewhere is
killed, until none is left or :data:`STOP_S` passes."""

PACK = f"""$folders = [Collections.Stack]::new()
$folders.Push([IO.DirectoryInfo]::new('{WORKDIR}'))
while ($folders.Count) {{
  $folder = $folders.Pop()
  if (-not $folder.Exists) {{ "$($folder.FullName) is gone"; exit 1 }}
  if ($folder.Attributes -band [IO.FileAttributes]::ReparsePoint) {{
    "$($folder.FullName) is a link to a folder"; exit 1
  }}
  foreach ($inner in $folder.EnumerateDirectories()) {{ $folders.Push($inner) }}
}}
$part = '{ARCHIVE}.' + $PID
& "$env:SystemRoot\\System32\\tar.exe" -czf $part -C '{WORKDIR}' .
if ($LASTEXITCODE) {{ "tar.exe exited $LASTEXITCODE"; exit 1 }}
Move-Item -LiteralPath $part -Destination '{ARCHIVE}' -Force
(Get-Item -LiteralPath '{ARCHIVE}').Length
"""
"""Packs the work directory into :data:`ARCHIVE` and prints its size last. A folder that is a
link (a junction or a folder symlink), the work directory included, is refused: tar.exe would
follow it out of the work directory. The archive is written under this run's own name and
moved into place whole, so a pack sent twice never leaves a torn one."""
