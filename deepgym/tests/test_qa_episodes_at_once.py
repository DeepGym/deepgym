"""QA plays the wrong versions of an episode four at a time, and in local mode one at a time. Each
keeps its own result, whichever ends first, and a provider that fails is asked before many are
lost."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from deepgym.core import DeepGym
from deepgym.models import Action, MultiTurnEnvironment, RunResult, Trajectory
from deepgym.qa import QAOptions, run_qa
from deepgym.qa.episode_mutants import replay_mutants
from deepgym.qa.evidence import lost_run
from deepgym.qa.outage import QAClient
from deepgym.qa.report import QACheck, QAReport
from tests.provider_outages import (  # noqa: F401
    DOWN,
    SAID,
    Provider,
    ask_provider,
    provider_fixture,
    reports_fixture,
)
from tests.test_qa_artifact_checks import _ledger, _write
from tests.test_qa_no_verdict import _judged

_PLANS = [[Action(content=str(n))] for n in range(10)]
_GYM = MultiTurnEnvironment(task='t')


def _played(actions: list[Action]) -> tuple[Trajectory, RunResult]:
    """An episode of *actions*, and its grade. Both tell which of the plans it was."""
    number = int(actions[0].content)
    return Trajectory(steps=[], total_reward=number), _judged(number / 10)


def _all_played(dg: DeepGym) -> bool:
    """Whether each of the plans gets its own trajectory and grade."""
    played = replay_mutants(_GYM, _PLANS, QAClient(dg))
    return [(taken, result.score) for taken, result in played] == [
        (taken, result.score) for taken, result in map(_played, _PLANS)
    ]


def test_four_are_played_at_a_time_and_stay_in_order(monkeypatch: pytest.MonkeyPatch) -> None:
    ask_provider(monkeypatch, works=True)
    together, others_done = threading.Barrier(4), threading.Event()

    def play(env: object, actions: list[Action], dg: object) -> tuple[Trajectory, RunResult]:
        number = int(actions[0].content)
        if number < 8:  # two groups of four, whose first one ends last
            together.wait(20)
        if number == 0:
            assert others_done.wait(20)
        if number == 3:
            others_done.set()
        return _played(actions)

    monkeypatch.setattr('deepgym.qa.outage.play_actions', play)

    assert _all_played(DeepGym(mode='local'))


def test_in_local_mode_one_is_played_after_the_other(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each may need a port or a file of this machine for itself."""
    at_work = threading.Lock()

    def play(env: object, actions: list[Action], dg: object) -> tuple[Trajectory, RunResult]:
        assert at_work.acquire(blocking=False)
        time.sleep(0.02)
        at_work.release()
        return _played(actions)

    monkeypatch.setattr('deepgym.qa.outage.play_actions', play)

    assert _all_played(DeepGym(mode='local'))


def test_one_that_is_lost_is_played_again_in_its_place(monkeypatch: pytest.MonkeyPatch) -> None:
    ask_provider(monkeypatch, works=True)
    tries: list[str] = []

    def play(env: object, actions: list[Action], dg: object) -> tuple[Trajectory | None, RunResult]:
        tries.append(actions[0].content)
        if actions[0].content == '5' and tries.count('5') == 1:
            return None, lost_run(DOWN)
        return _played(actions)

    monkeypatch.setattr('deepgym.qa.outage.play_actions', play)

    assert _all_played(DeepGym(mode='local'))
    assert sorted(tries) == sorted([*map(str, range(10)), '5'])


def _mutants_of(report: QAReport) -> QACheck:
    (check,) = (check for check in report.checks if check.name == 'mutants_killed')
    return check


@pytest.fixture(name='gym')
def gym_fixture(tmp_path: Path) -> Path:
    """A gym whose report has 17 wrong versions."""
    report = json.dumps({'A': 7, 'B': 11, **dict.fromkeys('uvwxyz', 0)})
    kept = '{k: v for k, v in report.items() if v} == want and len(report) == 8'
    return _ledger(tmp_path, kept, _write(report))


def _qa(gym: Path) -> QAReport:
    return run_qa(gym, DeepGym(mode='local'), QAOptions(reruns=0, mutants=True))


def test_a_provider_that_fails_among_them_leaves_the_gym_inconclusive(
    provider: Provider, gym: Path
) -> None:
    whole = _qa(gym)
    assert whole.passed and _mutants_of(whole).details == '17/17 data mutants killed in docker mode'
    before = provider.requests - 17 * 2  # two sandboxes each

    provider.requests, provider.fails, provider.after = 0, DOWN, before + 17
    failed = _qa(gym)

    assert failed.status == 'inconclusive' and SAID in failed.outage.why
    assert before + 17 < provider.requests <= before + 17 + 4
