"""What OpenRLHF's endpoint makes of a run that still goes at its request's deadline: a 0 only if
the answer may be why. E2B can take minutes before its code starts."""

from __future__ import annotations

import asyncio
import contextlib
import functools
import math
import sys
import threading
import types
from collections.abc import Callable, Collection, Iterator

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from deepgym import DeepGym, answer_clock
from deepgym.answer_clock import AnswerClock, answer_next, clocked
from deepgym.benchmark_envs import _run_sandbox_runner
from deepgym.harbor import HarborTask
from deepgym.harbor.agent import run_agent
from deepgym.integrations import openrlhf
from deepgym.judge import JudgeJob
from deepgym.models import Environment, RunResult
from deepgym.sandbox import LocalExecutor, error_result, run_judge_in_sandbox
from tests.test_harbor import HELLO
from tests.test_harbor_isolation import _ENCODED, _IDS, _PROBE
from tests.test_sandboxes import FakeSandbox, provider_box

_ENV = Environment(task='t', verifier_code='return 1.0\n')
_JUDGE_USERS = ('useradd', '0 999 987 /usr/bin/python3 0 -cap_0')


class E2B:
    """E2B for one run, on a stand-in SDK. It gives no answer to the step named *silent*, until the
    *clock* ends: the ``creation``, the start of the ``boot`` command, of the ``setup`` command or
    of the ``answer``, an ``upload``, or the ``end`` of the answer's command, which it reported to
    have started. If it ``lost`` the answer's start, it lists that command as running, once."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, silent: str, clock: Clock) -> None:
        box, fake, _ = provider_box(monkeypatch, 'e2b')
        fake.answers.insert(0, _JUDGE_USERS)
        monkeypatch.setattr(sys.modules['deepgym.sandboxes.e2b'], 'E2BSandbox', type(box))
        self._sdk, self._silent = sys.modules['e2b'], silent
        self._client = client = self._sdk.Sandbox.create()
        self._answer, self._clock = client.commands.run, clock
        self._commands = iter(('boot', 'setup', 'answer'))
        self._running: Iterator[types.SimpleNamespace] = iter(())
        client.commands.run, client.commands.connect = self._run, self._connect
        client.commands.list = lambda **options: [*self._running]
        client.files.write_files = lambda *args, **options: self._step('upload')
        monkeypatch.setattr(self._sdk.Sandbox, 'create', self._create)

    def _step(self, step: str) -> None:
        if step == self._silent:
            self._hang()

    def _hang(self) -> None:
        self._clock.sleep(math.inf)
        raise RuntimeError('the test is over')  # after a lost connection it would ask on

    def _create(self, **options: object) -> object:
        self._step('creation')
        if self._silent == 'a 504':
            raise ConnectionError('504: Failed to place sandbox')
        return self._client

    def _run(self, script: str, **options: object) -> object:
        if not options.get('background'):
            return self._answer(script, **options)
        step = next(self._commands)
        self._step(step)
        if step == 'answer' and self._silent == 'lost':
            self._running = iter([types.SimpleNamespace(pid=1, args=['-l', '-c', script])])
            raise self._sdk.SandboxUnreachableException('502 Bad Gateway')
        if step == 'answer':
            return types.SimpleNamespace(pid=1, wait=lambda **heard: self._step('end'))
        return self._answer(script, **options)

    def _connect(self, pid: int, **options: object) -> object:
        self._hang()


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Iterator[Clock]:
    """The time of an endpoint with one run."""
    with Clock.of_the_endpoint(monkeypatch) as clock:
        yield clock


def _graded(dg: DeepGym, env: Environment = _ENV, output: str = 'x = 1') -> tuple[float, str]:
    """The reward and the error type of one *output* in ``nan`` mode."""
    app = FastAPI()
    app.include_router(openrlhf.create_openrlhf_router(env, dg, infra_failure_score='nan'))
    reply = TestClient(app).post('/reward/score', json={'prompts': ['p'], 'outputs': [output]})
    (reward,), (error_type,) = reply.json()['rewards'], reply.json()['error_types']
    return reward, error_type


@pytest.mark.parametrize('silent', ['creation', 'boot', 'setup', 'upload', 'answer'])
def test_a_run_that_waits_for_e2b_before_its_answer_starts_has_no_verdict(
    monkeypatch: pytest.MonkeyPatch, clock: Clock, silent: str
) -> None:
    """The answer may be right: nothing of it can be why the run still goes."""
    E2B(monkeypatch, silent, clock)

    reward, error_type = _graded(DeepGym(mode='e2b'))

    assert math.isnan(reward) and error_type == 'deadline_exceeded'


def test_a_sandbox_that_e2b_cannot_start_has_no_verdict(
    monkeypatch: pytest.MonkeyPatch, clock: Clock
) -> None:
    monkeypatch.setattr(openrlhf, '_RETRY_DELAY_S', 0.0)
    E2B(monkeypatch, 'a 504', clock)

    reward, error_type = _graded(DeepGym(mode='e2b'))

    assert math.isnan(reward) and error_type == 'sandbox_error'


@pytest.mark.parametrize('silent', ['end', 'lost'], ids=['it started', 'E2B found it running'])
def test_an_answer_that_hangs_scores_zero(
    monkeypatch: pytest.MonkeyPatch, clock: Clock, silent: str
) -> None:
    E2B(monkeypatch, silent, clock)

    assert _graded(DeepGym(mode='e2b')) == (0.0, 'deadline_exceeded')


def test_an_answer_that_hangs_on_this_machine_scores_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(openrlhf, '_REQUEST_BUDGET_S', 3.0)
    runs_it = 'from deepgym_solution import run_solution\nrun_solution(solution_path)\nreturn 1.0\n'
    env = Environment(task='t', verifier_code=runs_it, timeout=6)

    graded = _graded(DeepGym(mode='local'), env, 'import time\ntime.sleep(60)\n')

    assert graded == (0.0, 'deadline_exceeded')


class Clock:
    """The time of an endpoint whose runs only wait. Once each run that has a slot waits, it moves
    to the next moment that one waits for, or to the end of the endpoint's own wait. So the machine
    can be as slow as it likes."""

    def __init__(self, slots: int) -> None:
        self._now, self._slots, self._over = 0.0, slots, False
        self._awaited: list[float] = []
        self._moved = threading.Condition()

    @classmethod
    @contextlib.contextmanager
    def of_the_endpoint(cls, patch: pytest.MonkeyPatch, slots: int = 1) -> Iterator[Clock]:
        """In the block, the endpoint goes by this clock. The runs that still wait end with it."""
        clock = cls(slots)
        patch.setattr(answer_clock, 'time', clock)
        patch.setattr(openrlhf, 'time', clock)
        waits = types.SimpleNamespace(**{**vars(asyncio), 'wait': clock.wait})
        patch.setattr(openrlhf, 'asyncio', waits)
        try:
            yield clock
        finally:
            with clock._moved:
                clock._over = True
                clock._moved.notify_all()

    def monotonic(self) -> float:
        return self._now

    def sleep(self, seconds: float) -> None:
        """Wait in a run, until the test is over at most."""
        with self._moved:
            moment = self._now + seconds
            self._awaited.append(moment)
            self._moved.wait_for(lambda: self._now >= moment or self._over)
            self._awaited.remove(moment)

    async def wait(self, runs: Collection[asyncio.Future], timeout: float) -> None:
        """What the endpoint takes for ``asyncio.wait``."""
        end, turns = self._now + timeout, 0
        while self._now < end and (going := sum(not run.done() for run in runs)):
            with self._moved:
                if len(self._awaited) >= min(going, self._slots):
                    # One that is awake again but not yet out of `sleep` holds the clock.
                    self._now = max(self._now, min(end, *self._awaited))
                    self._moved.notify_all()
            await asyncio.sleep(0.001)
            turns += 1  # and no seconds, which a machine that stands still would use up
            assert turns < 100_000, 'fewer runs go on than have a slot'
        if self._now >= end:
            self._now += 0.001  # a wait that runs out comes back a little late


class Timed(DeepGym):
    """Grades an answer such as ``0.5, 1``: it starts 0.5 s after its run did, takes 1 s and is
    right."""

    clock: Clock

    def run(self, env: Environment, model_output: str, **options: object) -> RunResult:
        starts, takes = (float(part) for part in model_output.split(','))
        self.clock.sleep(starts)
        answer_next()
        self.clock.sleep(takes)
        right = {'score': 1.0, 'error_type': None}
        return error_result(Exception('x')).model_copy(update=right)


@pytest.mark.parametrize(
    ('slots', 'outputs', 'said'),
    [
        (9, ['9, 0', '0, 0', '0, 9', '0, 0', '9, 0', '0, 9'], ['none', 1, 0, 1, 'none', 0]),
        (9, ['0.2, 9', '1.4, 9', '1.4, 0.2'], [0, 'none', 1]),
        (16, ['0, 0.65'] * 80, [1] * 64 + ['none'] * 16),
    ],
    ids=['each has a clock of its own', 'one that started late', 'right ones that queue'],
)
def test_an_answer_scores_zero_only_for_time_it_had_to_itself(
    monkeypatch: pytest.MonkeyPatch, slots: int, outputs: list[str], said: list[float | str]
) -> None:
    """In 3 s, of which it may lose 1 s. Without a verdict nobody knows how good it is."""
    monkeypatch.setattr(openrlhf, '_REQUEST_BUDGET_S', 3.0)
    monkeypatch.setattr(answer_clock, 'SLOW_S', 1.0)
    dg, app = Timed(mode='local'), FastAPI()
    router = openrlhf.create_openrlhf_router(
        _ENV, dg, infra_failure_score='nan', max_parallel=slots
    )
    app.include_router(router)
    with Clock.of_the_endpoint(monkeypatch, slots) as dg.clock:
        reply = TestClient(app).post('/reward/score', json={'prompts': outputs, 'outputs': outputs})

    rewards = reply.json()['rewards']
    assert ['none' if math.isnan(reward) else reward for reward in rewards] == said


@pytest.mark.parametrize('whose', ['a gym', 'a client', 'a step of a client', 'a wrapped run'])
def test_a_grade_that_is_not_the_last_is_no_score(
    monkeypatch: pytest.MonkeyPatch, whose: str
) -> None:
    """A class of the caller's own may go on after a grade, or change it."""
    monkeypatch.setattr(openrlhf, '_REQUEST_BUDGET_S', 3.0)
    over = threading.Event()

    def halved(result: RunResult) -> RunResult:
        over.wait(30)
        return result.model_copy(update={'score': 0.5})

    class Gym(Environment):
        def run_with_deepgym(self, dg: DeepGym, model_output: str) -> RunResult:
            return halved(dg.run(_ENV, model_output))

    class Client(DeepGym):
        def run(self, env: Environment, model_output: str, **options: object) -> RunResult:
            return halved(super().run(env, model_output))

    class Step(DeepGym):
        def _run_local(self, env: Environment, model_output: str) -> RunResult:
            return halved(super()._run_local(env, model_output))

    dg = {'a client': Client, 'a step of a client': Step}.get(whose, DeepGym)(mode='local')
    env = Gym(task='t', verifier_code='return 1.0') if whose == 'a gym' else _ENV
    if whose == 'a wrapped run':
        run = dg.run
        dg.run = functools.wraps(run)(lambda *given, **options: halved(run(*given, **options)))
    graded = _graded(dg, env)
    over.set()

    assert graded == (0.0, 'deadline_exceeded')


class _Noted(AnswerClock):
    """Notes what *box* had done by each start of an answer."""

    def __init__(self, box: FakeSandbox) -> None:
        super().__init__()
        self._box, self.before = box, []

    def start(self) -> None:
        super().start()
        self.before.append((len(self._box.commands), len(self._box.uploads)))


def _judge(box: FakeSandbox) -> None:
    run_judge_in_sandbox(box, JudgeJob.for_environment(_ENV, 'x = 1'))


def _script(box: FakeSandbox) -> None:
    run_agent(box, HarborTask.from_dir(HELLO), 'echo hello')


def _patch(box: FakeSandbox) -> None:
    client = types.SimpleNamespace(open_sandbox=lambda env: box)
    _run_sandbox_runner(_ENV, client, 'runner', {}, patch_text='patch', timeout=1)


@pytest.mark.parametrize(
    ('graded', 'users', 'command'),
    [
        (_judge, _JUDGE_USERS, '/judge/verifier.py'),
        (_script, ('useradd', f'{_IDS}\n/app'), '/agent.sh'),
        (_patch, _JUDGE_USERS, 'deepgym_runner.py'),
    ],
    ids=['by the judge', 'as a Harbor script', 'as a patch'],
)
def test_the_answer_starts_with_the_command_that_runs_it(
    graded: Callable[[FakeSandbox], None], users: tuple[str, str], command: str
) -> None:
    """After everything that DeepGym does itself in the sandbox before."""
    box = FakeSandbox(True, [users, _PROBE, _ENCODED])
    clock = _Noted(box)

    with clocked(clock), contextlib.suppress(Exception):  # it prints nothing that can be judged
        graded(box)

    commands, uploads = clock.before[0]
    assert command in box.commands[commands] and uploads
    assert not any(command in earlier for earlier in box.commands[:commands])


def test_the_answer_starts_with_the_local_judge() -> None:
    """And nobody is told outside the block."""
    clock = _Noted(FakeSandbox(True, []))
    with clocked(clock):
        LocalExecutor().run(JudgeJob.for_environment(_ENV, 'x = 1'))
    LocalExecutor().run(JudgeJob.for_environment(_ENV, 'x = 1'))
    assert len(clock.before) == 1
