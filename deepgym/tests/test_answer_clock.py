"""When the answer that a run grades may be why the run still goes, for OpenRLHF's endpoint."""

from __future__ import annotations

import contextlib
import math
import shutil
import subprocess
import sys
import threading
import time
import types
from collections.abc import Callable

import pytest

from deepgym import DeepGym, answer_clock
from deepgym.answer_clock import (
    AnswerClock,
    Making,
    answer_graded,
    answer_next,
    clocked,
    making_a_sandbox,
)
from deepgym.benchmark_envs import _run_sandbox_runner
from deepgym.exceptions import SandboxDiedError
from deepgym.harbor import HarborTask
from deepgym.harbor.agent import run_agent
from deepgym.integrations import openrlhf
from deepgym.models import Environment, VerifierResult
from deepgym.sandbox import ExecutionResult
from deepgym.sandboxes import ExecResult
from tests.e2b_clock import Clock
from tests.test_harbor import HELLO
from tests.test_harbor_isolation import _IDS
from tests.test_openrlhf_deadline import _ENV
from tests.test_sandbox_lifetime import e2b_sandbox_class, plan_of
from tests.test_sandboxes import FakeSandbox

_NOW, _NEVER = 150.0, math.inf
_GRADE = ExecutionResult(VerifierResult(score=1.0, passed=True))
_RUNS_IT = 'from deepgym_solution import run_solution\nrun_solution(solution_path)\nreturn 1.0'


@pytest.mark.parametrize(
    ('started', 'made', 'why'),
    [
        (_NEVER, [], False),
        (160, [], False),
        (20, [], True),
        (21, [], False),
        (9, [(0, 8)], True),
        (10, [(20, 30)], True),
        (10, [(20, 31)], False),
        (10, [(20, 26), (40, 45)], False),
        (10, [(120, _NEVER)], False),
        (10, [(145, _NEVER)], True),
        (10, [(0, 15)], True),
        (10, [(155, 200)], True),
        (10, [(20, _NEVER, 40)], True),
        (10, [(20, _NEVER, 160)], False),
    ],
    ids=[
        'it never started', 'it started later', 'it started in time', 'it started late',
        'its own sandbox came before it', "its grader's came in time", "its grader's took long",
        'two took long', "its grader's is still made", 'it used up the time itself',
        'it started meanwhile', "its grader's took long later", 'it made it late',
        'it turned out later that it made it late',
    ],
)  # fmt: skip
def test_an_answer_may_be_why_if_it_had_130_of_the_150_s(
    started: float, made: list[tuple[float, ...]], why: bool
) -> None:
    """As it stood then, however late it is asked."""
    clock = AnswerClock()
    clock._started, clock._made = started, [Making(*span) for span in made]
    assert clock.may_be_why(_NOW, 150.0) is why


@pytest.mark.parametrize('final', [True, False], ids=['the first is final', 'the run goes on'])
def test_a_grade_counts_from_when_it_is_there(final: bool) -> None:
    before = time.monotonic()
    with clocked(clock := AnswerClock(final)):
        assert answer_graded(_GRADE) is _GRADE
    assert clock.grade(before) is None
    assert clock.grade(time.monotonic()) is (_GRADE if final else None)


def test_a_callers_wrapper_that_passes_attributes_on_starts_the_clock_itself() -> None:
    """It does not know when its command starts, whatever it says that it has."""

    class Wrapper:
        def __getattr__(self, name: str) -> object:
            return None

    clock = AnswerClock()
    with clocked(clock):
        answer_next(Wrapper())
    assert clock._started < _NEVER


def test_a_sandbox_that_is_made_in_another_counts_once() -> None:
    """As E2B's part of opening a fresh one does."""
    clock = AnswerClock()
    with clocked(clock):
        with making_a_sandbox(), making_a_sandbox():
            pass
        with making_a_sandbox():
            pass
    assert len(clock._made) == 2


def test_a_plain_one_is_asked_for_in_time_and_only_for_one_that_takes_long(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    time = Clock()
    monkeypatch.setattr(answer_clock, 'time', time)
    monkeypatch.setattr(answer_clock, 'threading', time)
    monkeypatch.setattr(answer_clock, 'SLOW_S', 0.6)
    asked: list[float] = []

    def works() -> bool:
        assert threading.current_thread().daemon  # Python's end does not wait for it
        asked.append(time.monotonic())
        return True

    with making_a_sandbox(works):
        time.sleep(0.5)  # nobody has a clock on it
    with clocked(clock := AnswerClock()):
        with making_a_sandbox(works):
            pass
        time.sleep(0.5)
        assert not asked
        with making_a_sandbox(works):
            time.sleep(0.5)
    assert len(asked) == 1 and asked[0] - clock._made[-1].began < 0.5
    assert [each.proved < _NEVER for each in clock._made] == [False, True]


@pytest.mark.parametrize('fresh', [False, True], ids=['by itself', 'in a fresh grader'])
def test_a_creation_that_e2b_refuses_first_counts_once(
    monkeypatch: pytest.MonkeyPatch, fresh: bool
) -> None:
    """A small plan refuses the lifetime, so E2B is asked twice, one after the other."""
    sandbox_class, asked = e2b_sandbox_class(monkeypatch, plan_of(1))
    create = sys.modules['e2b'].Sandbox.create

    def slow(**options: object) -> object:
        time.sleep(0.2)
        return create(**options)

    monkeypatch.setattr(sys.modules['e2b'].Sandbox, 'create', slow)
    clock, began = AnswerClock(), time.monotonic()
    with clocked(clock), making_a_sandbox() if fresh else contextlib.nullcontext():
        sandbox_class()
    took = time.monotonic() - began

    assert len(asked) == 2 and len(clock._made) == (1 if fresh else 2)
    assert 0.4 <= sum(each.ended - each.began for each in clock._made) <= took


def test_with_no_thread_left_a_sandbox_is_made_all_the_same(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """It is not compared with a plain one then, so the time stays the provider's."""

    def none_left(thread: threading.Thread) -> None:
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(threading.Thread, 'start', none_left)
    with clocked(clock := AnswerClock()), making_a_sandbox(lambda: True):
        clock.start()
    (making,) = clock._made
    assert making.ended < _NEVER == making.proved


def test_an_agent_that_breaks_its_sandbox_has_its_0_before_that_goes() -> None:
    class Breaks(FakeSandbox):
        def exec(self, command: str, **options: object) -> ExecResult:
            if '/agent.sh' in command:
                raise SandboxDiedError('the sandbox stopped')
            return super().exec(command, **options)

    clock, seen = AnswerClock(), []
    box = Breaks(True, [('useradd', f'{_IDS}\n/app')])
    box.delete = lambda: seen.append(clock.grade(time.monotonic()))
    with clocked(clock):
        result = run_agent(box, HarborTask.from_dir(HELLO), 'exit')

    assert (result.score, result.error_type) == (0, 'policy_sandbox_failure')
    assert seen == [result] and openrlhf._unfinished(clock, _NEVER) is result


def _single(box: FakeSandbox) -> None:
    DeepGym(mode='local')._run_in(box, _ENV, 'x = 1')


def _patch(box: FakeSandbox) -> None:
    client = types.SimpleNamespace(open_sandbox=lambda env: box)
    _run_sandbox_runner(_ENV, client, 'runner', {}, patch_text='patch', timeout=1)


@pytest.mark.parametrize('run', [_single, _patch], ids=['by the judge', 'a patch'])
def test_a_grade_is_there_before_the_sandbox_goes(
    monkeypatch: pytest.MonkeyPatch, run: Callable[[FakeSandbox], None]
) -> None:
    monkeypatch.setattr('deepgym.sandbox.parse_wrapped_output', lambda *output: _GRADE)
    monkeypatch.setattr('deepgym.benchmark_envs._parse_runner_output', lambda *output: _GRADE)
    clock, seen = AnswerClock(), []
    box = FakeSandbox(True, [('useradd', '0 999 987 /usr/bin/python3 0 -cap_0')])
    box.delete = lambda: seen.append(clock.grade(time.monotonic()))
    with clocked(clock):
        run(box)
    assert seen == [_GRADE] and clock._started <= clock._graded


@pytest.mark.parametrize(
    ('verifier', 'ends', 'score'),
    [('return 1.0', True, 1), ('return 0.0', True, 0), (_RUNS_IT, True, 0), (_RUNS_IT, False, 0)],
    ids=['right', 'wrong', 'it hangs', 'its judge hangs too'],
)
def test_a_grade_on_this_machine_is_there_before_the_clean_up(
    monkeypatch: pytest.MonkeyPatch, verifier: str, ends: bool, score: float
) -> None:
    clock, seen, remove = AnswerClock(), [], shutil.rmtree
    communicate = subprocess.Popen.communicate

    def removed(path: str, **options: object) -> None:
        seen.append(clock.grade(time.monotonic()))
        remove(path, **options)

    def judged(process: subprocess.Popen, *given: object, **options: object) -> tuple:
        printed = communicate(process, *given, **options)
        if not ends and process.args[-1].endswith('solution.py'):
            raise subprocess.TimeoutExpired('the judge', 1, output=printed[0])
        return printed

    monkeypatch.setattr('deepgym.judge.shutil.rmtree', removed)
    monkeypatch.setattr(subprocess.Popen, 'communicate', judged)
    env = Environment(task='t', verifier_code=verifier, timeout=2)
    with clocked(clock):
        result = DeepGym(mode='local').run(env, 'import time\ntime.sleep(60)\n')
    assert result.has_verdict and result.score == seen[-1].verifier_result.score == score


def test_a_grade_that_its_exit_code_does_not_back_is_no_verdict() -> None:
    with clocked(clock := AnswerClock()):
        answer_graded(ExecutionResult(_GRADE.verifier_result, exit_code=2))
    outcome = openrlhf._unfinished(clock, _NEVER)
    assert not outcome.has_verdict and outcome.error_type == 'verifier_error'
