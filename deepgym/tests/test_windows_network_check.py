"""The Windows network check (``windows_scripts.REACH_OUTSIDE``) run under PowerShell, with a
stand-in for the connection it makes: a sandbox is refused when either public address
connects, at once or within the wait, and only then. CI has ``pwsh``; elsewhere it may not."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from deepgym.windows_scripts import REACH_OUTSIDE

PWSH = shutil.which('pwsh')
CONNECT = '[Net.Sockets.TcpClient]::new()'

STAND_IN = """
function New-StandInClient {  # connects to port 443 of $opens, $after_ms after it starts
  $client = [pscustomobject]@{ Opens = $false; ReadyAt = $null }
  $client | Add-Member ScriptMethod ConnectAsync {
    param($target, $port)
    $this.Opens = $port -eq 443 -and $target -in $script:opens
    $this.ReadyAt = (Get-Date).AddMilliseconds($script:after_ms)
    $task = [pscustomobject]@{ Client = $this }
    $task | Add-Member ScriptProperty IsCompleted { (Get-Date) -ge $this.Client.ReadyAt }
    $task
  }
  $client | Add-Member ScriptProperty Connected { $this.Opens -and (Get-Date) -ge $this.ReadyAt }
  $client | Add-Member ScriptMethod Dispose { }
  $client
}
"""

pytestmark = pytest.mark.skipif(
    PWSH is None and not os.environ.get('CI'), reason='needs pwsh (PowerShell), as CI has'
)


@pytest.mark.parametrize(
    ('opens', 'after_ms', 'code', 'said'),
    [
        ((), 0, 0, 'blocked'),
        (('1.1.1.1',), 0, 1, 'reached 1.1.1.1 with the network blocked'),
        (('8.8.8.8',), 0, 1, 'reached 8.8.8.8 with the network blocked'),
        (('1.1.1.1', '8.8.8.8'), 1500, 1, 'reached 1.1.1.1, 8.8.8.8 with the network blocked'),
    ],
    ids=['neither', 'the first', 'the second', 'both, within the wait'],
)
def test_the_network_check_refuses_a_connection_to_either_address(
    tmp_path: Path, opens: tuple[str, ...], after_ms: int, code: int, said: str
) -> None:
    assert REACH_OUTSIDE.count(CONNECT) == 1
    script = tmp_path / 'check.ps1'
    targets = ', '.join(f"'{target}'" for target in opens)
    script.write_text(
        f'$opens = @({targets})\n$after_ms = {after_ms}\n{STAND_IN}'
        + REACH_OUTSIDE.replace(CONNECT, 'New-StandInClient'),
        encoding='utf-8',
    )
    ran = subprocess.run(
        [str(PWSH), '-NoProfile', '-NonInteractive', '-File', str(script)],
        capture_output=True, text=True, timeout=60, check=False,
    )  # fmt: skip

    assert (ran.returncode, ran.stdout.strip()) == (code, said), ran.stderr
