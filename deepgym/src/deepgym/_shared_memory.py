"""Remove what a stopped agent left in shared memory: its entries under /dev/shm and its
System V shared memory segments, message queues and semaphore sets.

A session runs this standalone in the sandbox as root (``python3 -I -S -c SOURCE UID``),
stdlib only, once no process of the agent's user is left (see
``SandboxBackend.stop_agent_processes``). These live in memory and outlast the processes
that made them, so left in place they could starve the verifier of the memory it runs in.
"""

from __future__ import annotations

import os
import stat
import subprocess
import sys

SHM_DIR = '/dev/shm'
SYSVIPC_DIR = '/proc/sysvipc'
# Each kind of System V object: its /proc/sysvipc table and ipcrm's flag for it.
_SYSV = (('shm', '-m'), ('msg', '-q'), ('sem', '-s'))


def release(uid: int) -> None:
    """Remove every entry *uid* owns under /dev/shm and every System V object it owns or
    created (an owner may hand an object to another uid, never its creator).

    Raises:
        ValueError: If *uid* is root's.
        OSError: If an entry can't be removed.
        subprocess.CalledProcessError: If ipcrm can't remove an object.
    """
    if uid <= 0:
        raise ValueError('Refusing to release root as an agent')
    _remove_owned(SHM_DIR, uid)
    for kind, flag in _SYSV:
        if ids := _sysv_ids(os.path.join(SYSVIPC_DIR, kind), uid):
            subprocess.run(['ipcrm', *(arg for ident in ids for arg in (flag, ident))], check=True)


def _remove_owned(top: str, uid: int) -> None:
    """Remove every entry *uid* owns under *top*, deepest first, never following a link."""
    for folder, folders, files in os.walk(top, topdown=False):
        for name in folders + files:
            path = os.path.join(folder, name)
            entry = os.lstat(path)
            if entry.st_uid == uid:
                (os.rmdir if stat.S_ISDIR(entry.st_mode) else os.unlink)(path)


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
