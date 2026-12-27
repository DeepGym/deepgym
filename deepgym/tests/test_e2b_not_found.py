"""E2B's front end does not find a sandbox that E2B's API calls running, as while a snapshot of it
is taken. It has stopped only if that goes on."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from deepgym.exceptions import (
    SandboxDiedError,
    SandboxError,
    SandboxExpiredError,
    is_infrastructure_failure,
)
from deepgym.sandboxes.protocol import ExecResult
from tests.e2b_clock import time
from tests.e2b_exec_support import (
    BAD_GATEWAY,
    CONTACT,
    NOT_FOUND,
    Client,
    StoppedError,
    UnreachableError,
    open_e2b,
)

_MISSING = StoppedError(NOT_FOUND)


@pytest.fixture
def e2b(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[tuple[object, Client]]:
    yield from open_e2b(monkeypatch, tmp_path)


@pytest.mark.parametrize(
    ('plan', 'answers'),
    [
        (['missing'], []),
        (['late'], [_MISSING, None, _MISSING, _MISSING]),  # the search, the state, the exit code
        (['unfound:0.1'], []),
        (['drop:0.1'], [_MISSING] * 4),
    ],
    ids=['its start', 'questions', 'its stream', 'four in a row'],
)
def test_a_sandbox_that_is_not_found_for_a_moment_runs_on(
    e2b: tuple[object, Client], plan: list[str], answers: list[Exception | None]
) -> None:
    """E2B's front end says so while a snapshot of it is taken. E2B's API calls it running."""
    box, client = e2b
    client.plan, client.answers = [*plan], [*answers]
    if plan == ['missing']:  # it was never started, so nothing can say how it ended
        with pytest.raises(SandboxError, match='may have run already') as lost:
            box.exec('true', timeout=30)
        assert is_infrastructure_failure(lost.value)
    else:
        assert box.exec('sleep 0.5; echo out; exit 3', timeout=30) == ExecResult(3, 'out\n')


@pytest.mark.parametrize('plan', ['missing', 'unfound:0.1', 'drop:0.1'])
def test_one_that_stays_not_found_has_stopped(
    e2b: tuple[object, Client], monkeypatch: pytest.MonkeyPatch, plan: str
) -> None:
    """E2B's API can call it running for minutes."""
    box, client = e2b
    monkeypatch.setattr(sys.modules[CONTACT], '_GONE_S', 0.4)
    client.plan, client.answers = [plan], [_MISSING] * 100
    started = time.monotonic()
    with pytest.raises(SandboxDiedError, match='stopped running'):
        box.exec('sleep 5', timeout=30)
    assert 0.4 <= time.monotonic() - started < 3


def test_an_answer_in_between_says_that_it_runs(
    e2b: tuple[object, Client], monkeypatch: pytest.MonkeyPatch
) -> None:
    box, client = e2b
    monkeypatch.setattr(sys.modules[CONTACT], '_GONE_S', 0.4)
    client.plan, client.answers = ['drop:0.1'], [_MISSING, *[None] * 20, _MISSING, _MISSING]
    assert box.exec('sleep 1.5; echo out', timeout=30) == ExecResult(0, 'out\n')
    assert not client.answers


def test_one_that_e2b_retires_while_it_is_measured_is_not_broken(
    e2b: tuple[object, Client], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its lifetime can end while a fresh sandbox is tried."""
    box, client = e2b
    monkeypatch.setattr(sys.modules[CONTACT], 'UNREACHABLE_S', 0.5)

    def works() -> bool:
        client.info = sys.modules['e2b'].SandboxNotFoundException('no such sandbox')
        box._expires_at = time.monotonic()
        return True

    box.policy_ran, box._works = True, works
    client.plan, client.answers = ['drop:0.1'], [UnreachableError(BAD_GATEWAY)] * 100
    with pytest.raises(SandboxExpiredError):
        box.exec('sleep 5', timeout=30)
