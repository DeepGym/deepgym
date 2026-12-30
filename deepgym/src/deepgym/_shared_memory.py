"""Remove what a stopped agent left in shared memory: its entries under /dev/shm and its
System V shared memory segments, message queues and semaphore sets.

A session runs this standalone in the sandbox as root (``python3 -I -S -c SOURCE UID``),
stdlib only, once no process of the agent's user is left (see
``SandboxBackend.stop_agent_processes``). These live in memory and outlast the processes
that made them, so left in place they could starve the verifier of the memory it runs in.
"""

from __future__ import annotations

import os
import subprocess
import sys
from functools import partial

SHM_DIR = '/dev/shm'
SYSVIPC_DIR = '/proc/sysvipc'
# Each kind of System V object: its /proc/sysvipc table and ipcrm's flag for it.
_SYSV = (('shm', '-m'), ('msg', '-q'), ('sem', '-s'))
_AT_ONCE = 1000
"""How many entries one ``rm`` is given: the system takes a command only up to some length."""


def release(uid: int) -> None:
    """Remove every entry *uid* owns under /dev/shm and every System V object it owns or
    created (an owner may hand an object to another uid, never its creator).

    Raises:
        ValueError: If *uid* is root's.
        subprocess.CalledProcessError: If an entry or an object can't be removed.
    """
    if uid <= 0:
        raise ValueError('Refusing to release root as an agent')
    _remove_owned(SHM_DIR, uid)
    for kind, flag in _SYSV:
        ids = _sysv_ids(os.path.join(SYSVIPC_DIR, kind), uid)
        if ids:
            command = ['ipcrm', *(arg for ident in ids for arg in (flag, ident))]
            # As *uid*: a container's root lacks the right to remove another user's.
            subprocess.run(command, check=True, preexec_fn=partial(os.setuid, uid))


def _remove_owned(top: str, uid: int) -> None:
    """Remove every entry *uid* owns under *top* with all that is in it, never following a link.

    ``rm`` does that, as folders in one another can go deeper than a path can be long, and
    than :func:`os.walk` can follow in some versions of Python.
    """
    owned = []
    for folder, folders, files in os.walk(top):
        names = {n for n in folders + files if _owner(os.path.join(folder, n)) == uid}
        owned += [os.path.join(folder, name) for name in names]
        folders[:] = set(folders) - names  # what is in the others goes with them
    for start in range(0, len(owned), _AT_ONCE):
        subprocess.run(['rm', '-rf', '--', *owned[start : start + _AT_ONCE]], check=True)


def _owner(path: str) -> int | None:
    """The uid that owns *path*. None if it is gone: a service may remove its own meanwhile."""
    try:
        return os.lstat(path).st_uid
    except FileNotFoundError:
        return None


def _sysv_ids(table: str, uid: int) -> list[str]:
    """The ids of the objects *uid* owns or created in a /proc/sysvipc *table*, whose first
    line names its columns; none on a kernel without System V IPC."""
    try:
        with open(table, encoding='ascii') as listing:
            header, *rows = listing.read().splitlines()
    except FileNotFoundError:
        return []
    columns = header.split()
    owners = (columns.index('uid'), columns.index('cuid'))
    return [
        fields[1]
        for fields in map(str.split, rows)
        if any(int(fields[column]) == uid for column in owners)
    ]


if __name__ == '__main__':
    release(int(sys.argv[1]))
