"""Which runs QA makes a second time, once the sandbox provider was asked and works, and when it
asks the provider a second time."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest

from deepgym.core import DeepGym
from deepgym.exceptions import SandboxDiedError, SandboxError
from deepgym.factory.scaffold import scaffold
from deepgym.harbor.agent import AgentRun
from deepgym.harbor.environment import HarborEnvironment
from deepgym.harbor.task import pack_files
from deepgym.qa.checks import harbor_constant_checks
from deepgym.qa.outage import QAClient
from deepgym.qa.report import read_report
from tests.e2b_clock import Clock
from tests.provider_outages import (  # noqa: F401
    DOWN,
    Provider,
    client_error,
    no_sandbox,
    provider_fixture,
    qa,
    reports_fixture,
)
from tests.test_factory import _cli
from tests.test_harbor_constants import _task

_LOST: dict[str, Callable[[pytest.MonkeyPatch], Exception]] = {
    "DeepGym's own": lambda _: DOWN,
    'a slow start': lambda _: SandboxError('Container did not start within 300s'),
    'of the network': lambda _: httpx.ReadTimeout('no answer'),
    "of the provider's client": lambda patch: client_error(
        patch, 'e2b.exceptions', 'SandboxException', '400: try again'
    ),
}


@pytest.mark.parametrize('error', _LOST.values(), ids=_LOST)
@pytest.mark.parametrize('at', [{1}, {1, 2}, {5}], ids=['in a batch', 'two of it', 'an attack'])
def test_a_run_that_was_lost_is_made_again(
    at: set[int],
    error: Callable[[pytest.MonkeyPatch], Exception],
    provider: Provider,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gym = scaffold('gym', 'function', tmp_path)
    assert qa(gym) == 0
    runs, provider.requests = provider.requests, 0
    provider.loses, provider.loses_with = at, error(monkeypatch)

    assert (qa(gym), provider.asked, provider.requests) == (0, 1, runs + len(at))


@pytest.mark.parametrize(('at', 'fewer'), [(1, 1), (5, 0)], ids=['the reference', 'an attack'])
def test_a_run_whose_sandbox_died_is_not(
    at: int, fewer: int, provider: Provider, reports: Path, tmp_path: Path
) -> None:
    """What ran in it may be why, so another run that is judged would hide it. No answer looks
    around where the reference did not pass."""
    gym = scaffold('gym', 'function', tmp_path)
    assert qa(gym) == 0
    runs, provider.requests = provider.requests, 0
    provider.loses, provider.loses_with = {at}, SandboxDiedError('the container stopped')

    assert (qa(gym), provider.asked, provider.requests) == (2, 1, runs - fewer)

    report = read_report(next(reports.glob('*.json')))
    assert report is not None and report.outage is None
    assert any('the container stopped' in check.details for check in report.checks)


@pytest.mark.parametrize('gone_for', [1, 2], ids=['a moment', 'longer'])
def test_a_provider_that_fails_at_once_is_asked_again(
    gone_for: int, provider: Provider, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A network that is gone for a moment ends no run over many gyms."""
    asked: list[float] = []
    clock = Clock()  # The pause counts from before the first ask, which a thread makes.

    def try_provider(dg: DeepGym, env: object) -> None:
        asked.append(clock.monotonic())
        if len(asked) <= gone_for:
            raise DOWN

    monkeypatch.setattr(DeepGym, 'try_provider', try_provider)
    monkeypatch.setattr('deepgym.qa.outage.time', clock)
    monkeypatch.setattr('deepgym.qa.outage._PAUSE_S', 0.3)
    provider.loses = {1}

    assert qa(scaffold('gym', 'function', tmp_path)) == (0 if gone_for == 1 else 2)

    first, second = asked
    assert second - first >= 0.3


def test_a_provider_that_fails_again_meanwhile_is_down(
    provider: Provider, reports: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It loses a run, works when it is asked, and loses the second try too: so it is asked once
    more, and the earlier report stays."""
    gym = scaffold('gym', 'function', tmp_path)
    assert qa(gym) == 0
    asked: list[None] = []

    def try_provider(dg: DeepGym, env: object) -> None:
        asked.append(None)
        if len(asked) > 1:
            raise DOWN

    monkeypatch.setattr(DeepGym, 'try_provider', try_provider)
    provider.requests, provider.loses = 0, {1, 4}

    assert (qa(gym), len(asked), provider.requests) == (2, 2, 4)

    report = read_report(next(reports.glob('*.json')))
    assert report is not None and report.passed and report.outage is not None


def test_a_provider_that_took_long_to_fail_is_not(
    provider: Provider, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = []

    def try_provider(dg: DeepGym, env: object) -> None:
        asked.append(time.sleep(0.3))
        raise DOWN

    monkeypatch.setattr(DeepGym, 'try_provider', try_provider)
    monkeypatch.setattr('deepgym.qa.outage._PAUSE_S', 0.2)
    provider.loses = {1}

    assert (qa(scaffold('gym', 'function', tmp_path)), len(asked)) == (2, 1)


@pytest.mark.parametrize('ends', ['raised', 'reported'])
def test_an_agent_phase_that_was_lost_is_run_again(
    ends: str, provider: Provider, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The one that a Harbor task's constant answers are made from."""
    from deepgym.session import failure_result

    env = HarborEnvironment.from_task(_task(tmp_path, {'decisions': [True, False]}))
    left = AgentRun(pack_files({'app/answer.json': b'[true, false]'}), '/app', False, 0)
    lost = [DOWN]

    def agent_phase(env: HarborEnvironment, dg: DeepGym, script: str) -> object:
        if not lost:
            return left
        error = lost.pop()
        if ends == 'raised':
            raise error
        return failure_result(error, 'box')

    monkeypatch.setattr(HarborEnvironment, 'run_agent_phase', agent_phase)
    monkeypatch.setattr(DeepGym, 'run', lambda dg, env, answer: failure_result(DOWN, 'box'))
    client = QAClient(DeepGym(mode='local'))

    checks = harbor_constant_checks(env, client)

    assert not lost
    # Once for it. For the answers after it, which no sandbox took, before the second try and after.
    assert provider.asked == 3
    assert [check.name for check in checks][0] == 'constant_empty_list'


def test_check_still_fails_what_needs_no_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A reference patch of a file that the gym does not have, while no provider answers."""
    gym = scaffold('gym', 'repo-patch', tmp_path)
    diff = gym / 'reference_solution.diff'
    name = next(line[6:] for line in diff.read_text().splitlines() if line.startswith('--- a/'))
    diff.write_text(diff.read_text().replace(name, 'nowhere.py'))
    no_sandbox(monkeypatch, httpx.ConnectError('no answer'))

    assert _cli('check', str(gym), '--mode', 'e2b') == 1

    assert 'nowhere.py' in capsys.readouterr().out
