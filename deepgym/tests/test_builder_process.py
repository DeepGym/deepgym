"""run_cli ends every process the CLI leaves in its group, on any POSIX Python."""

import os
import sys
import time
from pathlib import Path

import pytest

from deepgym.factory.builder_process import run_cli

pytestmark = pytest.mark.skipif(os.name != 'posix', reason='process groups are POSIX')
_CLI = """import subprocess, sys
print('event', flush=True)
subprocess.Popen([sys.executable, '-c',
                  'import pathlib, sys, time; time.sleep(3); pathlib.Path(sys.argv[1]).touch()',
                  sys.argv[1]])
sys.exit(3)
"""


@pytest.mark.parametrize('headless', [True, False])
def test_the_cli_group_is_killed_when_the_cli_exits(tmp_path: Path, headless: bool) -> None:
    marker = tmp_path / 'left-running-wrote'
    argv = [sys.executable, '-c', _CLI, str(marker)]
    started = time.monotonic()
    result = run_cli(argv, tmp_path, dict(os.environ), headless=headless)
    assert result.returncode == 3
    assert result.stdout == ('event\n' if headless else None)
    time.sleep(max(0.0, started + 5 - time.monotonic()))
    assert not marker.exists()  # Killed with the group before its write at 3 s.
