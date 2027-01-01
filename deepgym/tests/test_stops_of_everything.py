"""``systemctl stop`` and the like send their signal to every process of a service, so also to the
judge of an answer. That looks as if the answer had ended it, which is a judged 0. The watcher of
the process that grades is hit as well, and no answer reaches that one."""

from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import time
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from deepgym import AsyncDeepGym, DeepGym, process_groups, sandbox
from deepgym.exceptions import SandboxUnreachableError
from deepgym.models import Action, Environment, MultiTurnEnvironment, RunResult
from deepgym.session import LocalBackend, Session
from tests import test_stop_witness
from tests.test_ctrl_c import _LONG_S, _until
from tests.test_stop_witness import _LINUX, _hold

default_stops = test_stop_witness.default_stops  # Bound here so pytest finds them by name.
own_watcher = test_stop_witness.own_watcher
pytestmark = test_stop_witness.pytestmark

_ANSWER = 'def f(n): return n'
_JUDGE = """def verify(path, test_cases_path=None):
    import os, time
    from pathlib import Path
    from deepgym_solution import load_solution
    if {after_it} and not load_solution(path).f(1):
        return 0.0
    folder = Path({folder!r})
    (folder / 'part').write_text(str(os.getpid()))
    (folder / 'part').rename(folder / 'judge')
    while not (folder / 'score').exists():
        time.sleep(0.01)
    return float((folder / 'score').read_text())
"""
"""It has run the answer, or has not yet, and waits until it is told its score. A wrong answer gets
its 0 at once."""
_STOPS = [signal.SIGTERM, signal.SIGHUP, signal.SIGINT]


def _env(folder: Path, after_it: bool = True) -> Environment:
    code = _JUDGE.format(folder=str(folder), after_it=after_it)
    return Environment(
        task='t', verifier_code=code, verifier_mode='verify_function', timeout=_LONG_S
    )


def _judge(folder: Path) -> int:
    """The process number of the judge at work in *folder*."""
    _until((folder / 'judge').exists)
    return int((folder / 'judge').read_text())


@contextmanager
def _graded(
    run: Callable[[Environment], RunResult], folder: Path, after_it: bool = True
) -> Iterator[Future[RunResult]]:
    """What *run* makes of an answer whose judge is at work in *folder*. The judge ends with the
    test, also if no signal has ended it."""
    with ThreadPoolExecutor(1) as pool:
        try:
            yield pool.submit(run, _env(folder, after_it))
        finally:
            (folder / 'score').touch()  # Empty, if it has been told none.


@pytest.fixture
def long_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let the watcher take its time to end, as on a busy machine."""
    for module in (process_groups, sandbox):
        monkeypatch.setattr(module, 'STOP_SHOWS_S', _LONG_S)


def _alone(env: Environment) -> RunResult:
    return DeepGym(mode='local').run(env, _ANSWER)


def _with_asyncio(env: Environment) -> RunResult:
    return asyncio.run(AsyncDeepGym(mode='local').run(env, _ANSWER))


@pytest.mark.usefixtures('long_wait')
@pytest.mark.parametrize('run', [_alone, _with_asyncio])
@pytest.mark.parametrize('after_it', [True, False], ids=['after the answer', 'before it'])
@pytest.mark.parametrize('stop', _STOPS)
def test_a_run_whose_judge_it_ends_has_no_verdict(
    stop: signal.Signals, after_it: bool, run: Callable[[Environment], RunResult], tmp_path: Path
) -> None:
    """The judge goes first, and the watcher a little later. Before the answer has run, the
    verifier would look broken."""
    with _graded(run, tmp_path, after_it) as graded:
        judge, watcher = _judge(tmp_path), process_groups.watcher().pid
        os.kill(judge, stop)
        time.sleep(0.1)
        os.kill(watcher, stop)
        with pytest.raises(SandboxUnreachableError, match='interrupted'):
            graded.result(_LONG_S)


@pytest.mark.usefixtures('long_wait')
@pytest.mark.parametrize('run', [_alone, _with_asyncio])
def test_nor_has_one_whose_stop_shows_late(
    run: Callable[[Environment], RunResult], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The watcher ends during a look, and when that goes on, the time to wait is over."""
    held_up = [0]
    clock = SimpleNamespace(monotonic=lambda: time.monotonic() + sum(held_up), sleep=time.sleep)
    for module in (process_groups, sandbox):
        monkeypatch.setattr(module, 'time', clock)
    with _graded(run, tmp_path) as graded:
        judge, watcher = _judge(tmp_path), process_groups.watcher()

        def look(real: Callable[[], int | None] = watcher.poll) -> int | None:
            if (code := real()) is None:
                os.kill(watcher.pid, signal.SIGTERM)
                watcher.wait(_LONG_S)
                held_up.append(2 * _LONG_S)
            return code

        monkeypatch.setattr(watcher, 'poll', look)
        os.kill(judge, signal.SIGTERM)
        with pytest.raises(SandboxUnreachableError, match='interrupted'):
            graded.result(_LONG_S)


@pytest.mark.parametrize('run', [_alone, _with_asyncio])
def test_nor_has_one_whose_judge_it_ends_before_that_begins(
    run: Callable[[Environment], RunResult], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The judge is held until a watcher has heard of it, which is another one then."""
    release = process_groups.Held.release

    def hit(held: process_groups.Held, judge: int) -> None:
        for each in (judge, held.watcher.pid):
            os.kill(each, signal.SIGTERM)
        held.watcher.wait(_LONG_S)
        release(held, judge)

    monkeypatch.setattr(process_groups.Held, 'release', hit)
    with pytest.raises(SandboxUnreachableError, match='interrupted'):
        run(_env(tmp_path))


def test_a_run_that_begins_as_the_watcher_ends_has_another(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The system closes what a process has open before anybody can see that it has ended."""
    ends = subprocess.Popen(['sh', '-c', 'exec <&-; sleep 1'], bufsize=0, stdin=subprocess.PIPE)
    monkeypatch.setattr(process_groups, '_watcher', ends)
    (tmp_path / 'score').write_text('1.0')
    time.sleep(0.5)

    assert _alone(_env(tmp_path)).score == 1.0


@pytest.mark.parametrize('run', [_alone, _with_asyncio])
@pytest.mark.parametrize('stop', _STOPS)
def test_an_answer_that_ends_its_judge_alone_keeps_its_0(
    stop: signal.Signals, run: Callable[[Environment], RunResult], tmp_path: Path
) -> None:
    with _graded(run, tmp_path) as graded:
        os.kill(_judge(tmp_path), stop)
        result = graded.result(_LONG_S)

    assert (result.score, result.error_type, result.has_verdict) == (0.0, 'solution_error', True)


@pytest.mark.usefixtures('long_wait')
async def test_while_it_waits_for_the_watcher_the_event_loop_goes_on(tmp_path: Path) -> None:
    graded = asyncio.create_task(AsyncDeepGym(mode='local').run(_env(tmp_path), _ANSWER))
    os.kill(await asyncio.to_thread(_judge, tmp_path), signal.SIGTERM)
    await asyncio.sleep(0.1)
    process_groups.watcher().terminate()
    with pytest.raises(SandboxUnreachableError, match='interrupted'):
        await graded


def test_a_watcher_that_ended_in_another_way_shows_no_stop(tmp_path: Path) -> None:
    """Linux kills a process itself if the memory runs out."""
    with _graded(_alone, tmp_path) as graded:
        judge = _judge(tmp_path)
        os.kill(process_groups.watcher().pid, signal.SIGKILL)
        os.kill(judge, signal.SIGTERM)
        result = graded.result(_LONG_S)

    assert (result.score, result.has_verdict) == (0.0, True)


@pytest.mark.usefixtures('long_wait')
@pytest.mark.parametrize('run', [_alone, _with_asyncio])
def test_a_run_that_ends_as_usual_waits_for_no_stop(
    run: Callable[[Environment], RunResult], tmp_path: Path
) -> None:
    (tmp_path / 'score').write_text('0.0')
    with _graded(run, tmp_path) as graded:
        result = graded.result(_LONG_S / 2)  # A wait would take twice as long.

    assert (result.score, result.has_verdict) == (0.0, True)


@pytest.mark.parametrize('run', [_alone, _with_asyncio])
@pytest.mark.parametrize('score', [1.0, 0.7, 0.0])
def test_only_full_marks_count_of_a_judge_that_lives_on(
    score: float, run: Callable[[Environment], RunResult], tmp_path: Path
) -> None:
    """What it ran may have been hit, and then it gives less than the answer deserves."""
    with _graded(run, tmp_path) as graded:
        _judge(tmp_path)
        (watcher := process_groups.watcher()).terminate()
        watcher.wait(_LONG_S)
        (tmp_path / 'score').write_text(str(score))
        if score == 1:
            assert graded.result(_LONG_S).score == 1.0
        else:
            with pytest.raises(SandboxUnreachableError, match='interrupted'):
                graded.result(_LONG_S)


@_LINUX
@pytest.mark.usefixtures('long_wait')
@pytest.mark.parametrize('run', [_alone, _with_asyncio])
def test_a_0_that_comes_just_before_the_watcher_ends_does_not_count_either(
    run: Callable[[Environment], RunResult], tmp_path: Path
) -> None:
    """A verifier can catch the signal and give it. The watcher can't end yet here."""
    with _graded(run, tmp_path) as graded:
        _judge(tmp_path)
        _hold(watcher := process_groups.watcher())
        watcher.terminate()
        (tmp_path / 'score').write_text('0.0')
        time.sleep(0.6)
        watcher.send_signal(signal.SIGCONT)
        with pytest.raises(SandboxUnreachableError, match='interrupted'):
            graded.result(_LONG_S)


def _at_work(session: Session) -> int:
    """The process number of the command or verifier at work in the local *session*."""
    noted = session._backend._dir / 'at work'
    _until(lambda: noted.exists() and noted.read_text())
    return int(noted.read_text())


_WAITS = 'echo $$ > "at work"; exec sleep 600'
_CHECKS = """import os, time
open('answer').close()
with open('at work', 'w') as file:  # One that closes by itself swallows what a handler raises.
    file.write(str(os.getpid()))
for _ in range(6000):  # A signal that comes just before a sleep is handled after it.
    time.sleep(0.1)
"""
_CATCHES_IT = """import signal
def caught(*_):
    print('{"score": 0.0, "passed": false}')
    raise SystemExit
signal.signal(signal.SIGTERM, caught)
"""


@pytest.mark.usefixtures('long_wait')
def test_a_local_session_whose_command_it_ends_has_no_verdict() -> None:
    env = MultiTurnEnvironment(task='t', final_verifier_code='print(0.0)', timeout_per_step=_LONG_S)
    with ThreadPoolExecutor(1) as pool, Session(env, LocalBackend()) as session:
        session.start()
        step = pool.submit(session.step, Action(action_type='bash', content=_WAITS))
        os.kill(_at_work(session), signal.SIGTERM)
        time.sleep(0.1)
        process_groups.watcher().terminate()
        with pytest.raises(SandboxUnreachableError, match='interrupted'):
            step.result(_LONG_S)
        assert not session.score().has_verdict


@pytest.mark.parametrize('code', [1, 0])
def test_a_command_that_lives_on_counts_only_if_it_worked(code: int) -> None:
    """What it ran was hit."""
    env = MultiTurnEnvironment(task='t', final_verifier_code='print(0.0)', timeout_per_step=_LONG_S)
    with ThreadPoolExecutor(1) as pool, Session(env, LocalBackend()) as session:
        session.start()
        runs = f'sleep 600 & echo $! > "at work"; wait; exit {code}'
        step = pool.submit(session.step, Action(action_type='bash', content=runs))
        at_work = _at_work(session)
        (watcher := process_groups.watcher()).terminate()
        watcher.wait(_LONG_S)
        os.kill(at_work, signal.SIGTERM)
        if code:
            with pytest.raises(SandboxUnreachableError, match='interrupted'):
                step.result(_LONG_S)
        else:
            assert step.result(_LONG_S).observation.metadata['exit_code'] == 0


@pytest.mark.parametrize('code', [_CHECKS, _CATCHES_IT + _CHECKS], ids=['ended', 'gives a 0'])
def test_a_local_session_whose_verifier_it_hits_has_no_verdict_either(code: str) -> None:
    env = MultiTurnEnvironment(task='t', final_verifier_code=code, timeout_per_step=_LONG_S)
    with ThreadPoolExecutor(1) as pool, Session(env, LocalBackend()) as session:
        session.start()
        session.step(Action(action_type='write_file', path='answer', content='42'))
        score = pool.submit(session.score)
        for hit in (process_groups.watcher().pid, _at_work(session)):
            os.kill(hit, signal.SIGTERM)
        with pytest.raises(SandboxUnreachableError, match='interrupted'):
            score.result(_LONG_S)


def test_a_command_that_ends_itself_is_a_step_of_the_agents() -> None:
    env = MultiTurnEnvironment(task='t', final_verifier_code='print(0.0)')
    with Session(env, LocalBackend()) as session:
        session.start()
        done = session.step(Action(action_type='bash', content='kill $$'))

    assert done.observation.metadata['exit_code'] == -signal.SIGTERM


@pytest.mark.usefixtures('long_wait')
def test_a_command_that_fails_as_usual_waits_for_no_stop() -> None:
    with ThreadPoolExecutor(1) as pool:
        assert pool.submit(LocalBackend().exec, 'exit 1', 600).result(_LONG_S / 2).exit_code == 1
