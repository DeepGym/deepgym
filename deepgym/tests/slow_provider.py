"""A stand-in for a sandbox provider that takes a while to make a sandbox and to delete it."""

from __future__ import annotations

import atexit
import threading
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from uuid import uuid4

from deepgym import core
from deepgym.exceptions import SandboxError
from deepgym.judge import JudgeJob
from deepgym.sandboxes import open_now

_AT_WORK_S = 120  # Longer than a test waits.


class SlowProvider:
    """It has a file in *folder*/has for each of its sandboxes. A judge that is at work in one has a
    file in *folder*/judges, and ends only with its sandbox. Each request to delete one is a file in
    *folder*/deletes. The first for each fails if *loses_one*, and all do once its client ended, as
    Modal's does with Python."""

    def __init__(
        self, folder: Path, starts_s: float = 0, deletes_s: float = 0, loses_one: bool = False
    ) -> None:
        self.has, self.judges, self.deletes = folder / 'has', folder / 'judges', folder / 'deletes'
        self.starts_s, self.deletes_s, self.loses_one = starts_s, deletes_s, loses_one
        for each in (self.has, self.judges, self.deletes):
            each.mkdir(parents=True)
        self.ended = threading.Event()
        atexit.register(self.ended.set)

    def stand_in(self, setattr_: Callable[[object, str, object], None] = setattr) -> None:
        """Have the client's mode ``docker`` use it."""
        setattr_(core, 'check_provider', lambda provider: None)
        setattr_(core, 'open_sandbox', lambda *_: open_now.opened(partial(_Box, self)))
        setattr_(core, 'run_judge_in_sandbox', self._judge)

    def _judge(self, box: _Box, job: JudgeJob) -> None:
        (self.judges / box.id).touch()
        box.gone.wait(_AT_WORK_S)
        raise SandboxError('The sandbox is gone')


class _Box:
    def __init__(self, provider: SlowProvider) -> None:
        self.id, self.gone, self._provider = uuid4().hex, threading.Event(), provider
        (provider.has / self.id).touch()
        time.sleep(provider.starts_s)

    def delete(self) -> bool:
        lost = self._provider.loses_one and not list(self._provider.deletes.glob(f'{self.id} *'))
        (self._provider.deletes / f'{self.id} {uuid4().hex}').touch()
        time.sleep(self._provider.deletes_s)
        if lost or self._provider.ended.is_set():
            return False
        (self._provider.has / self.id).unlink(missing_ok=True)
        self.gone.set()
        open_now.discard(self)
        return True
