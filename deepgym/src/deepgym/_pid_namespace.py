"""Keep every session agent process in one kernel-owned lifetime (sandbox-only)."""

from __future__ import annotations

import json
import os
import select
import signal
import subprocess
import sys
import time
from pathlib import Path

# System calls that Python has a function for since 3.9: the same numbers on every machine.
_PIDFD_SEND_SIGNAL, _PIDFD_OPEN = 424, 434


def _system_call(number: int, *args: int | None) -> int:
    """Make the call *number*, which returns -1 for an error."""
    import ctypes  # Not every Python has it, and one since 3.9 needs none of this.

    returned = ctypes.CDLL(None, use_errno=True).syscall(number, *args)
    if returned == -1:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))
    return returned


def _open(pid: int) -> int:
    """A descriptor of the process *pid*, which no later process with that number gets."""
    if hasattr(os, 'pidfd_open'):
        return os.pidfd_open(pid)
    return _system_call(_PIDFD_OPEN, pid, 0)


def _send(descriptor: int, signum: int) -> None:
    """Send *signum* to the process of *descriptor*."""
    if hasattr(signal, 'pidfd_send_signal'):
        signal.pidfd_send_signal(descriptor, signum)
    else:
        _system_call(_PIDFD_SEND_SIGNAL, descriptor, signum, None, 0)


def keep(directory: Path) -> None:
    """Act as the trusted PID 1, reaping orphaned setup and agent children."""
    if os.getpid() != 1:
        raise RuntimeError('Agent keeper is not PID 1')

    def reap(signum: int, frame: object) -> None:
        try:
            while os.waitpid(-1, os.WNOHANG)[0]:
                pass
        except ChildProcessError:
            pass

    signal.signal(signal.SIGCHLD, reap)
    (directory / 'ready').touch()
    while True:
        signal.pause()


def create(directory: Path, uid: int) -> None:
    """Create and pin PID/mount namespaces before any agent process can start.

    Args:
        directory: Root-only control directory created by SandboxBackend.
        uid: Exclusive, non-root agent UID.

    Raises:
        RuntimeError: If the namespace keeper cannot be established.
        subprocess.SubprocessError: If kernel containment is unavailable.
    """
    if uid <= 0:
        raise ValueError('Refusing to contain root as an agent')
    descriptor = _open(os.getpid())
    try:
        _send(descriptor, 0)
    finally:
        os.close(descriptor)
    wrapper = subprocess.Popen(
        [
            'unshare',
            '--pid',
            '--fork',
            '--mount-proc',
            '--kill-child=KILL',
            '--',
            sys.executable,
            '-I',
            __file__,
            'keep',
            str(directory),
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 10
        while not (directory / 'ready').exists():
            if wrapper.poll() is not None or time.monotonic() >= deadline:
                raise RuntimeError('Could not create the agent PID namespace')
            time.sleep(0.01)
        children = Path(f'/proc/{wrapper.pid}/task/{wrapper.pid}/children').read_text().split()
        if len(children) != 1:
            raise RuntimeError('Cannot identify the agent namespace init')
        init = int(children[0])
        # A mount namespace can be pinned only on a mount that is not shared, and a sandbox
        # that boots systemd shares its root mount: the directory gets a private one.
        for change in (['--bind', str(directory)], ['--make-private']):
            subprocess.run(['mount', *change, str(directory)], check=True, timeout=10)
        for namespace in ('pid', 'mnt'):
            target = directory / namespace
            target.touch(mode=0o600)
            subprocess.run(
                ['mount', '--bind', f'/proc/{init}/ns/{namespace}', str(target)],
                check=True,
                timeout=10,
            )
        (directory / 'identity.json').write_text(json.dumps({'pid': init, 'uid': uid}))
    except BaseException:
        wrapper.kill()
        wrapper.wait(timeout=10)
        raise


def verify_empty(uid: int, wait_s: float = 0.0) -> None:
    """Refuse live agent survivors once the agent's processes were killed.

    This scan is a postcondition, never the mechanism used to terminate processes. After
    a PID namespace teardown, all unprivileged creation paths must enter the now-dead
    namespace first. After a ``kill -9 -1`` run as the agent (a session without a
    namespace, see ``SandboxBackend.stop_agent_processes``), *wait_s* gives the kernel
    time to deliver the kills; 0 looks once.

    Raises:
        ValueError: If *uid* is root's.
        RuntimeError: If a process of *uid* still runs.
    """
    if uid <= 0:
        raise ValueError('Refusing to inspect root as an agent')
    deadline = time.monotonic() + wait_s
    while _runs_as(uid):
        if time.monotonic() >= deadline:
            raise RuntimeError('Agent process survived its stop; grading is unsafe')
        time.sleep(0.1)


def _runs_as(uid: int) -> bool:
    """Whether a process of *uid* still runs. A zombie does only as long as it has other threads:
    the kernel calls a process one as soon as its first thread has ended."""
    for entry in Path('/proc').iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            fields = dict(
                line.split(':', 1)
                for line in (entry / 'status').read_text().splitlines()
                if ':' in line
            )
        except (FileNotFoundError, ProcessLookupError):
            continue
        ended = fields['State'].strip().startswith('Z') and int(fields['Threads']) < 2
        if int(fields['Uid'].split()[0]) == uid and not ended:
            return True
    return False


def stop(directory: Path) -> None:
    """Kill the pinned namespace init from its ancestor, then verify kernel teardown.

    Raises:
        RuntimeError: If the init identity or namespace death cannot be established.
        OSError: If pidfds or namespace introspection are unavailable.
    """
    identity = json.loads((directory / 'identity.json').read_text())
    if identity['uid'] <= 0 or identity['pid'] <= 1:
        raise ValueError('Refusing root UID or host init as an agent namespace')
    if (directory / 'stopped').exists():
        verify_empty(identity['uid'])
        return
    descriptor = _open(identity['pid'])
    try:
        actual = Path(f'/proc/{identity["pid"]}/ns/pid').stat().st_ino
        if actual != (directory / 'pid').stat().st_ino:
            raise RuntimeError('Agent namespace init identity changed; refusing PID reuse')
        _send(descriptor, signal.SIGKILL)
        if not select.select([descriptor], [], [], 10)[0]:
            raise RuntimeError('Agent PID namespace did not terminate')
    finally:
        os.close(descriptor)
    verify_empty(identity['uid'])
    (directory / 'stopped').touch()


def main(argv: list[str]) -> None:
    """Run the operation *argv* names, with its arguments, as the command line does."""
    operation, path, *arguments = argv
    if operation == 'keep':
        keep(Path(path))
    elif operation == 'create':
        create(Path(path), int(arguments[0]))
    elif operation == 'stop':
        stop(Path(path))
    elif operation == 'verify_empty':
        verify_empty(int(path), float(arguments[0]))
    else:
        raise ValueError('Unknown namespace operation')


if __name__ == '__main__':
    main(sys.argv[1:])
