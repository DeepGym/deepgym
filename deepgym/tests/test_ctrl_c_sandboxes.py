"""Ctrl-C deletes the sandboxes of the batch that it leaves, also if it is pressed twice."""

from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from deepgym import AsyncDeepGym, DeepGym
from deepgym.exceptions import SandboxError
from deepgym.models import Environment, RunResult
from deepgym.process_groups import Runs
from deepgym.sandboxes import open_now
from deepgym.worker_pool import WorkerPool
from tests.slow_provider import SlowProvider
from tests.test_ctrl_c import _LONG_S, _running, _until

_ENV = Environment(task='t', verifier_code='return 1.0')
_PROGRAM = f"""
import asyncio, atexit, os, sys, threading, time
from pathlib import Path
sys.path.insert(0, {str(Path(__file__).parents[1])!r})
from deepgym import AsyncDeepGym, DeepGym, cli_interrupt, core
from deepgym.models import Environment
from tests.slow_provider import SlowProvider
kind, starts_s, deletes_s = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
SlowProvider(Path.cwd(), starts_s, deletes_s, loses_one='failed' in kind).stand_in()
env, answers = Environment(task='t', verifier_code='return 1.0'), ['1', '2', '3']
def batch(): DeepGym(mode='docker').run_batch(env, answers, max_parallel=2)
try:
    if kind == 'async':
        asyncio.run(AsyncDeepGym(mode='docker').run_batch(env, answers, max_parallel=2))
    elif 'thread' in kind:
        atexit.register(DeepGym(mode='docker').run, env, '4')
        mine = core.open_sandbox()
        Path('mine').write_text(mine.id)
        threading.Thread(target=batch).start()
        time.sleep(600)
    elif 'child' in kind:
        threading.Thread(target=batch).start()
        while len(os.listdir('judges')) < 2:
            time.sleep(0.02)
        if child := os.fork():
            os.waitpid(child, 0)
            print(len(os.listdir('has')), 'are there after it', flush=True)
            os._exit(0)
        sys.exit()
    batch()
except KeyboardInterrupt:
    if kind == 'command':
        cli_interrupt.end()
    raise
"""


class _Benchmark(Environment):
    """One that runs its answers itself."""

    def run_with_deepgym(self, dg: DeepGym, model_output: str) -> RunResult:
        return dg.run(_ENV, model_output)


@pytest.fixture
def provider(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SlowProvider:
    slow = SlowProvider(tmp_path / 'provider')
    slow.stand_in(monkeypatch.setattr)
    return slow


def _names(folder: Path) -> list[str]:
    return [path.name for path in folder.iterdir()] if folder.exists() else []


def _asked(folder: Path) -> int:
    """How often the provider was asked at most to delete the same sandbox."""
    return max(Counter(name.split()[0] for name in _names(folder / 'deletes')).values())


def _pressed(process: subprocess.Popen[str], times: int) -> str:
    """Press Ctrl-C, perhaps twice, wait until *process* is over, and return what it said."""
    for _ in range(times):
        os.killpg(process.pid, signal.SIGINT)
        time.sleep(0.5)
    return process.communicate(timeout=_LONG_S)[1]


@pytest.mark.parametrize('times', [1, 2])
@pytest.mark.parametrize('kind', ['batch', 'async'])
def test_a_program_leaves_no_sandbox_of_a_batch(kind: str, times: int, tmp_path: Path) -> None:
    """The judges would be at work for two minutes. Python waits for the threads that delete, but
    after another Ctrl-C it does not."""
    with _running(tmp_path, _PROGRAM, kind, '0', '1') as program:
        _until(lambda: len(_names(tmp_path / 'judges')) == 2)
        said = _pressed(program, times)

    assert 'KeyboardInterrupt' in said and not _names(tmp_path / 'has')
    assert _asked(tmp_path) <= 2  # Its own run asks too, when it ends.


@pytest.mark.parametrize('times', [1, 2])
@pytest.mark.parametrize('kind', ['batch', 'async'])
def test_one_that_was_starting_is_deleted_before_its_judge_starts(
    kind: str, times: int, tmp_path: Path
) -> None:
    with _running(tmp_path, _PROGRAM, kind, '1', '0') as program:
        _until(lambda: len(_names(tmp_path / 'has')) == 2)
        _pressed(program, times)

    assert not _names(tmp_path / 'has') and not _names(tmp_path / 'judges')


def test_a_command_says_how_many_it_deletes(tmp_path: Path) -> None:
    with _running(tmp_path, _PROGRAM, 'command', '0', '1') as program:
        _until(lambda: len(_names(tmp_path / 'judges')) == 2)
        said = _pressed(program, 1)

    assert (program.returncode, said) == (130, '\nInterrupted. Deleting 2 sandboxes.\n')
    assert not _names(tmp_path / 'has') and _asked(tmp_path) <= 2


@pytest.mark.parametrize('kind', ['a batch in another thread', 'a deletion that failed'])
def test_what_is_left_when_the_program_ends_is_deleted(kind: str, tmp_path: Path) -> None:
    """The first Ctrl-C does not end such a batch, and Python waits for it. The second ends that,
    and then nothing starts any more, not even in the program's own exit function. A sandbox that
    the program itself holds open stays."""
    with _running(tmp_path, _PROGRAM, kind, '0', '0') as program:
        _until(lambda: len(_names(tmp_path / 'judges')) == 2)
        _pressed(program, 2)

    mine = tmp_path / 'mine'
    assert _names(tmp_path / 'has') == ([mine.read_text()] if mine.exists() else [])
    assert len(_names(tmp_path / 'judges')) == 2


def test_the_sandboxes_of_other_runs_stay(provider: SlowProvider) -> None:
    dg = DeepGym(mode='docker')
    with ThreadPoolExecutor(1) as others:
        other = others.submit(dg.run_batch, _ENV, ['1'])
        _until(lambda: len(_names(provider.judges)) == 1)
        (its,) = _names(provider.has)
        with pytest.raises(KeyboardInterrupt), WorkerPool(1) as pool:
            ours = pool.submit(dg.run, _ENV, '1')
            _until(lambda: len(_names(provider.judges)) == 2)
            raise KeyboardInterrupt
        with pytest.raises(SandboxError, match='interrupted'):
            ours.result(_LONG_S)
        try:
            assert _names(provider.has) == [its] and not other.done()
        finally:
            open_now.delete_all()


@pytest.mark.parametrize('env', [_ENV, _Benchmark(task='t', verifier_code='return 1.0')])
def test_a_run_that_nobody_awaits_any_more_ends(env: Environment, provider: SlowProvider) -> None:
    async def cancel() -> None:
        run = asyncio.create_task(AsyncDeepGym(mode='docker').run(env, '1'))
        while not _names(provider.judges):
            await asyncio.sleep(0.02)
        run.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run
        _until(lambda: not _names(provider.has))  # Its judge would be at work for longer.

    asyncio.run(cancel())


@pytest.mark.parametrize('during', ['the shutdown', 'the end of the runs'])
def test_pressing_it_again_does_not_cut_the_end_short(
    during: str, provider: SlowProvider, monkeypatch: pytest.MonkeyPatch, heeds_ctrl_c: None
) -> None:
    shut_down, end = WorkerPool.shutdown, open_now.end

    def pressed_in_the_shutdown(pool: WorkerPool, **options: bool) -> None:
        shut_down(pool, **options)
        signal.raise_signal(signal.SIGINT)

    def pressed_in_the_end(runs: Runs) -> None:
        signal.raise_signal(signal.SIGINT)
        end(runs)

    with pytest.raises(KeyboardInterrupt), WorkerPool(1) as pool:
        run = pool.submit(DeepGym(mode='docker').run, _ENV, '1')
        _until(lambda: _names(provider.judges))
        if during == 'the shutdown':
            monkeypatch.setattr(WorkerPool, 'shutdown', pressed_in_the_shutdown)
        else:
            monkeypatch.setattr(open_now, 'end', pressed_in_the_end)
        raise KeyboardInterrupt

    with pytest.raises(SandboxError, match='interrupted'):
        run.result(_LONG_S)
    assert not _names(provider.has)


@pytest.mark.parametrize('starts_s', [0, 0.5])
def test_a_sandbox_is_deleted_also_if_no_thread_can_start(
    starts_s: float, provider: SlowProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Python 3.12.0 to 3.12.2 starts none once it ends, and a machine can have too many."""

    def refuse(_: threading.Thread) -> None:
        raise RuntimeError("can't start new thread")

    provider.starts_s = starts_s
    with pytest.raises(KeyboardInterrupt), WorkerPool(1) as pool:
        run = pool.submit(DeepGym(mode='docker').run, _ENV, '1')
        _until(lambda: _names(provider.has if starts_s else provider.judges))
        monkeypatch.setattr(threading.Thread, 'start', refuse)
        raise KeyboardInterrupt

    with pytest.raises(SandboxError, match='interrupted'):
        run.result(_LONG_S)
    assert not _names(provider.has)


def test_a_forked_child_leaves_those_of_its_parent_alone(tmp_path: Path) -> None:
    with _running(tmp_path, _PROGRAM, 'a child', '0', '0') as program:
        said, _ = program.communicate(timeout=_LONG_S)

    assert said == '2 are there after it\n'
