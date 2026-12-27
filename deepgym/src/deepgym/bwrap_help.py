"""Why bwrap, the local sandbox on Linux, does not work on this machine, and the way out."""

from __future__ import annotations

import functools
import re
import shutil
import subprocess
from pathlib import Path

BWRAP_PROBE = ('bwrap', '--ro-bind', '/', '/', '--unshare-all', 'true')
"""A command that exits 0 where bwrap works."""

LINUX_GUIDE = (
    'https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/sandboxes.md#local-runs-on-linux'
)

_APPARMOR_LIMIT = Path('/proc/sys/kernel/apparmor_restrict_unprivileged_userns')
"""Holds 1 where AppArmor, as on Ubuntu 24.04, lets a program make the user namespaces that
bwrap needs only with a profile that allows it."""


def _apparmor_limits() -> bool:
    try:
        return _APPARMOR_LIMIT.read_text().strip() == '1'
    except OSError:  # a kernel without that limit, or one that shows it to no user
        return False


@functools.cache
def bwrap_help() -> str:
    """What to do where no local sandbox works: install bwrap, or what stops the one installed.

    It ends without a full stop, for the caller to go on with the other ways out.
    """
    if shutil.which(BWRAP_PROBE[0]) is None:
        return (
            'Install bubblewrap (on Debian and Ubuntu: sudo apt update && sudo apt install '
            'bubblewrap; on Fedora and Arch the package has the same name)'
        )
    try:
        probe = subprocess.run(
            BWRAP_PROBE, capture_output=True, text=True, errors='replace', timeout=10
        )
        said = ' '.join(probe.stderr.split())
    except (OSError, subprocess.SubprocessError) as exc:
        said = str(exc)
    if _apparmor_limits() and re.search('denied|not permitted', said):
        what, do = 'AppArmor stops it', 'Give it an AppArmor profile'
    else:
        what, do = 'it does not start', 'Make it work'
    return f'bwrap is installed, but {what} ({said}). {do} ({LINUX_GUIDE})'
