"""Run the collect hooks of a Harbor task in the agent's sandbox, one after the other.

DeepGym runs this standalone there as root (``python3 -I -S -c SOURCE HOOKS``), stdlib only. HOOKS
is a JSON list with, for each hook, the ``argv`` that starts it as its own user, the folder ``cwd``
it starts in and its ``timeout`` in seconds. A hook is over when its shell ends or its time is up.
What it left running is there for the hooks after it, as in Harbor, and ends with the last one, so
that no later step finds it. Prints a line for each hook, :data:`MARK` and a JSON object (see
:func:`run`).
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import BinaryIO

MARK = 'deepgym-collect-hook '
KEPT_BYTES = 4000
"""How much of a hook's output is kept: its end, which says why the hook failed."""
_LAST_WORDS_S = 0.5
"""How long to wait for the end of a hook's output: what it left running can hold it open."""


class _End(threading.Thread):
    """Reads *output* as it comes, so that its writer never waits, and keeps the end of it."""

    def __init__(self, output: BinaryIO) -> None:
        super().__init__(daemon=True)
        self._output = output
        self.kept, self.size = b'', 0
        self.start()

    def run(self) -> None:
        while part := os.read(self._output.fileno(), 65536):
            self.kept, self.size = (self.kept + part)[-KEPT_BYTES:], self.size + len(part)


def run(argv: Sequence[str], cwd: str, timeout: float) -> dict[str, object]:
    """Run one hook.

    Returns:
        Its ``exit_code``, None if its time was up, the end of its ``output`` and the ``size`` of
        all of it in bytes.
    """
    try:
        hook = subprocess.Popen(
            argv,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    except (OSError, ValueError) as exc:  # no such folder, or a command that no program can get
        return {'exit_code': 126, 'output': str(exc), 'size': len(str(exc))}
    end = _End(hook.stdout)
    try:
        exit_code = hook.wait(timeout)
    except subprocess.TimeoutExpired:
        exit_code = None
        os.killpg(hook.pid, signal.SIGKILL)
        hook.wait()
    end.join(_LAST_WORDS_S)
    return {'exit_code': exit_code, 'output': end.kept.decode(errors='replace'), 'size': end.size}


def adopt() -> None:
    """Have Linux make this process the parent of whatever a hook leaves behind."""
    import ctypes  # here, as the host reads this module too, and Windows has no use for it

    pr_set_child_subreaper = 36
    if ctypes.CDLL(None, use_errno=True).prctl(pr_set_child_subreaper, 1, 0, 0, 0):
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))


def end_children() -> None:
    """Kill every child, and theirs once they are ours, until none is left.

    As the CLI supervisor does (``_cli_worker.py``). Both files are alone in the sandbox, so
    neither can import the other.
    """
    children = Path('/proc/thread-self/children')
    while True:
        try:
            if os.waitpid(-1, os.WNOHANG)[0]:
                continue
        except ChildProcessError:
            return
        for child in children.read_text().split():  # unreaped, so no other process has its number
            os.kill(int(child), signal.SIGKILL)


def main(hooks: Sequence[dict[str, object]]) -> None:
    """Run *hooks* and end what they left."""
    adopt()
    for hook in hooks:
        # On a line of its own: an image's greeting may come first and end without a newline.
        print(f'\n{MARK}{json.dumps(run(**hook))}', flush=True)
    end_children()


if __name__ == '__main__':
    main(json.loads(sys.argv[1]))
