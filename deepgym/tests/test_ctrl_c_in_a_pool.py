"""Ctrl-C ends the runs of the batch that it leaves, as it ends a single run, and no others."""

from __future__ import annotations

import subprocess
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import pytest

from deepgym import DeepGym
from deepgym.exceptions import SandboxError
from deepgym.models import Environment
from deepgym.process_groups import Held, runs_here
from deepgym.worker_pool import WorkerPool
from tests.test_ctrl_c import _HANGS, _LONG_S, _after_ctrl_c, _running, _runs, _until

_BATCH = """
from deepgym import DeepGym
from deepgym.models import Environment

env = Environment(task='t', verifier_code={hangs!r}, timeout=600)
DeepGym(mode='local').run_batch(env, ['1', '2', '3'], max_parallel=2)
"""


def _waits(folder: Path) -> Environment:
    """One whose verifier notes in *folder* that it is at work, and returns 1 once it may."""
    code = f"""def verify(path, test_cases_path=None):
    import time
    from pathlib import Path
    open(path).close()
    Path({str(folder)!r}, 'at work').touch()
    while not Path({str(folder)!r}, 'go').exists():
        time.sleep(0.02)
    return 1.0
"""
    folder.mkdir()
    return Environment(task='t', verifier_code=code, timeout=600)


def test_a_program_ends_with_its_batch(tmp_path: Path) -> None:
    (started := tmp_path / 'started').mkdir()
    with _running(tmp_path, _BATCH.format(hangs=_HANGS.format(started=str(started)))) as program:
        _until(lambda: len([*started.iterdir()]) == 2)
        said = _after_ctrl_c(program)
    judges = [int(path.name) for path in started.iterdir()]
    assert said.endswith('KeyboardInterrupt\n') and len(judges) == 2
    _until(lambda: not any(map(_runs, judges)))


def _left(local_dg: DeepGym, env: Environment, at_work: Path) -> Future:
    """A run in a pool that Ctrl-C left once *at_work* was there."""
    with pytest.raises(KeyboardInterrupt), WorkerPool(1) as pool:
        run = pool.submit(local_dg.run, env, 'x = 1')
        _until(at_work.exists)
        raise KeyboardInterrupt
    return run


def test_only_the_runs_of_that_pool_end(local_dg: DeepGym, tmp_path: Path) -> None:
    ours, other = _waits(tmp_path / 'ours'), _waits(tmp_path / 'other')
    with ThreadPoolExecutor(2) as pool:
        others = [
            pool.submit(local_dg.run, other, 'x = 1'),
            pool.submit(local_dg.run_batch, other, ['x = 1']),
        ]
        try:
            _until((tmp_path / 'other/at work').exists)
            with pytest.raises(SandboxError, match='interrupted'):
                _left(local_dg, ours, tmp_path / 'ours/at work').result(_LONG_S)
        finally:
            (tmp_path / 'ours/go').touch()
            (tmp_path / 'other/go').touch()
        single, batch = (run.result(_LONG_S) for run in others)
        assert single.score == batch.results[0].score == 1.0


def test_a_run_that_was_about_to_start_does_not(local_dg: DeepGym, tmp_path: Path) -> None:
    env, began, may_go = _waits(tmp_path / 'ours'), threading.Event(), threading.Event()
    (tmp_path / 'ours/go').touch()

    def late() -> None:
        began.set()
        may_go.wait(_LONG_S)
        local_dg.run(env, 'x = 1')

    with pytest.raises(KeyboardInterrupt), WorkerPool(1) as pool:
        run = pool.submit(late)
        began.wait(_LONG_S)
        raise KeyboardInterrupt
    may_go.set()
    with pytest.raises(SandboxError, match='interrupted'):
        run.result(_LONG_S)
    assert not (tmp_path / 'ours/at work').exists()


def test_a_command_that_is_held_then_never_runs(tmp_path: Path) -> None:
    def start() -> int:
        runs_here.get().end()  # Ctrl-C comes after the last look at whether it did.
        with (
            Held(['touch', str(tmp_path / 'ran')]) as held,
            subprocess.Popen(held.argv, pass_fds=held.pass_fds, start_new_session=True) as command,
        ):
            held.release(command.pid)
            return command.wait(_LONG_S)

    with WorkerPool(1) as pool:
        assert pool.submit(start).result() == 1
    assert not (tmp_path / 'ran').exists()
