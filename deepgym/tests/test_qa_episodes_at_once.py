"""QA plays the wrong versions of an episode and the controls of a multi-turn gym four at a time,
and in local mode one at a time. Each keeps its own result, whichever ends first, and a provider
that fails is asked before many are lost."""

from __future__ import annotations

import json
import threading
import time
import weakref
from pathlib import Path

import pytest

from deepgym.core import DeepGym
from deepgym.exceptions import VerifierError
from deepgym.models import Action, MultiTurnEnvironment, RunResult, Trajectory
from deepgym.qa import QAOptions, run_qa
from deepgym.qa.artifact_checks import artifact_episode_check
from deepgym.qa.controls import controls_check
from deepgym.qa.episode_mutants import _mutation_check, replay_mutants
from deepgym.qa.evidence import lost_run
from deepgym.qa.outage import QAClient
from deepgym.qa.report import QACheck, QAReport
from deepgym.registry import load_environment_dir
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


def test_four_that_are_lost_after_a_verifier_broke_are_played_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The four before them were judged but for that one, so the provider is asked again."""
    ask_provider(monkeypatch, works=True)
    tries: list[int] = []

    def play(env: object, actions: list[Action], dg: object) -> tuple[Trajectory | None, RunResult]:
        tries.append(number := int(actions[0].content))
        if number == 1:
            return None, lost_run(VerifierError('no valid JSON'))
        if 4 <= number < 8 and tries.count(number) == 1:
            return None, lost_run(DOWN)
        return _played(actions)

    monkeypatch.setattr('deepgym.qa.outage.play_actions', play)

    played = replay_mutants(_GYM, _PLANS, QAClient(DeepGym(mode='local')))

    assert [at for at, (_, result) in enumerate(played) if not result.has_verdict] == [1]


def test_an_account_with_one_sandbox_at_a_time_gets_every_grade(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ask_provider(monkeypatch, works=True)
    sandbox = threading.Lock()

    def play(env: object, actions: list[Action], dg: object) -> tuple[Trajectory | None, RunResult]:
        if not sandbox.acquire(blocking=False):
            return None, lost_run(DOWN)
        time.sleep(0.02)
        sandbox.release()
        return _played(actions)

    monkeypatch.setattr('deepgym.qa.outage.play_actions', play)

    assert _all_played(DeepGym(mode='local'))


def _add_control(folder: Path, name: str, answer: object) -> None:
    path = folder / 'controls' / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(answer))


def test_controls_are_played_four_at_a_time_and_each_gets_its_own_score(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ask_provider(monkeypatch, works=True)
    together = threading.Barrier(4)

    def play(env: object, actions: list[Action], dg: object) -> tuple[Trajectory, RunResult]:
        together.wait(20)
        return _played(actions)

    monkeypatch.setattr('deepgym.qa.outage.play_actions', play)
    _add_control(tmp_path, 'must_fail/five.json', [{'content': '5'}])
    _add_control(tmp_path, 'must_fail/no_episode.json', 'some words')
    _add_control(tmp_path, 'must_pass/ten.json', [{'content': '10'}])

    check = controls_check(_GYM, tmp_path, QAClient(DeepGym(mode='local')), runs=2)

    assert check.status == 'fail'
    assert check.details.startswith('must_fail/no_episode.json is not an episode like')
    assert {name: run.score for name, run in check.graded.items()} == {
        'must_fail/five.json': 0.5,
        'must_pass/ten.json': 1.0,
    }


@pytest.fixture(name='kept')
def kept_fixture(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """For each episode, how many trajectories are still there from the groups of four before it.
    One may hold a screenshot of each step."""
    ask_provider(monkeypatch, works=True)
    trajectories: list[weakref.ref[Trajectory]] = []
    kept: list[int] = []
    one_by_one = threading.Lock()

    def play(env: object, actions: list[Action], dg: object) -> tuple[Trajectory, RunResult]:
        with one_by_one:
            before = trajectories[: len(kept) // 4 * 4]
            kept.append(sum(trajectory() is not None for trajectory in before))
            played = Trajectory(steps=[]), _judged(1.0)
            trajectories.append(weakref.ref(played[0]))
            return played

    monkeypatch.setattr('deepgym.qa.outage.play_actions', play)
    return kept


def test_what_controls_did_is_not_kept_once_they_are_judged(
    tmp_path: Path, kept: list[int]
) -> None:
    for number in range(6):
        _add_control(tmp_path, f'must_pass/{number}.json', [{'content': '7'}])

    check = controls_check(_GYM, tmp_path, QAClient(DeepGym(mode='local')), runs=2)

    assert check.status == 'pass'
    assert kept == [0] * 12


def _mutants_of(report: QAReport) -> QACheck:
    (check,) = (check for check in report.checks if check.name == 'mutants_killed')
    return check


@pytest.fixture(name='gym')
def gym_fixture(tmp_path: Path) -> Path:
    """A gym whose report has 17 wrong versions."""
    report = json.dumps({'A': 7, 'B': 11, **dict.fromkeys('uvwxyz', 0)})
    kept = '{k: v for k, v in report.items() if v} == want and len(report) == 8'
    return _ledger(tmp_path, kept, _write(report))


def test_what_wrong_versions_did_is_not_kept_once_they_are_judged(
    gym: Path, kept: list[int]
) -> None:
    artifact_episode_check(load_environment_dir(gym), QAClient(DeepGym(mode='local')), _judged(1.0))

    assert len(kept) == 17 and max(kept) <= 1  # the last one that was judged


def test_what_wrong_code_did_is_not_kept_once_it_is_judged(
    kept: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    code = 'def middle(low, high):\n    return low + (high - low) // 2\n'
    write = Action(action_type='write_file', path='middle.py', content=code)
    env = MultiTurnEnvironment(task='t', reference_actions=[write])
    monkeypatch.setattr('deepgym.qa.episode_mutants._session_runner', lambda dg: dg)

    _mutation_check(env, QAClient(DeepGym(mode='local')), {'middle.py': 0}, _judged(1.0))

    assert len(kept) > 4 and max(kept) <= 1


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
