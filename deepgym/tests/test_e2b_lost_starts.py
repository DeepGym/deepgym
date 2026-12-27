"""E2B does not report the start of a command, or of a sandbox. How long that is waited for."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from deepgym.exceptions import SandboxError, SandboxUnresponsiveError, is_infrastructure_failure
from deepgym.sandboxes.protocol import ExecResult
from tests.e2b_clock import time
from tests.e2b_exec_support import (
    BAD_GATEWAY,
    CONTACT,
    RECOVERY,
    Client,
    UnreachableError,
    open_touched,
)


@pytest.fixture
def e2b(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[tuple[object, Client]]:
    yield from open_touched(monkeypatch, tmp_path)


def _patience(monkeypatch: pytest.MonkeyPatch, seconds: float) -> None:
    monkeypatch.setattr(sys.modules[RECOVERY], '_START_S', seconds)
    monkeypatch.setattr(sys.modules[CONTACT], 'UNREACHABLE_S', seconds)


@pytest.mark.parametrize('kind', ['hung', 'mute'])
def test_a_command_is_looked_for_after_the_ten_minutes(
    e2b: tuple[object, Client], monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """Not at its own deadline, which can be far later. If it did start, it has its result. If not,
    E2B lost it: the sandbox answers."""
    box, client = e2b
    _patience(monkeypatch, 0.4)
    client.plan, started = [kind], time.monotonic()
    if kind == 'mute':
        assert box.exec('sleep 0.8; echo out', timeout=30) == ExecResult(0, 'out\n')
    else:
        with pytest.raises(SandboxError, match='no start for 0.4s') as lost:
            box.exec('true', timeout=30)
        assert is_infrastructure_failure(lost.value)
    assert time.monotonic() - started < 5


def test_the_ten_minutes_count_from_when_it_was_sent(
    e2b: tuple[object, Client], monkeypatch: pytest.MonkeyPatch
) -> None:
    """They do not start again once it is looked for."""
    box, client = e2b
    _patience(monkeypatch, 3)
    client.plan, client.answers = ['hung'], [UnreachableError(BAD_GATEWAY)] * 100
    started = time.monotonic()
    with pytest.raises(SandboxUnresponsiveError, match='gave no news of the command for 3s'):
        box.exec('true', timeout=30)
    assert 3 <= time.monotonic() - started < 5.5


def test_those_of_a_lost_stream_count_from_when_it_was_lost(
    e2b: tuple[object, Client], monkeypatch: pytest.MonkeyPatch
) -> None:
    """However long the command ran before."""
    box, client = e2b
    _patience(monkeypatch, 1)
    client.plan, client.answers = ['drop:1.5'], [UnreachableError(BAD_GATEWAY)] * 3
    assert box.exec('sleep 2.5; echo out', timeout=30) == ExecResult(0, 'out\n')
    assert not client.answers


def test_a_start_is_not_waited_for_longer_than_the_sandbox_lives(
    e2b: tuple[object, Client],
) -> None:
    """A plain one, which shows that E2B works, lives two minutes."""
    box, client = e2b
    box.lifetime_s = 0.4
    client.plan, started = ['hung'], time.monotonic()
    with pytest.raises(SandboxError, match='may have run already'):
        box.exec('true', timeout=30)
    assert time.monotonic() - started < 5


@pytest.mark.parametrize(
    'left', [0.001, -0.2, -60], ids=['just before', 'just after', 'a minute after']
)
def test_a_command_sent_as_the_lifetime_ends_gets_its_time(
    e2b: tuple[object, Client], left: float
) -> None:
    """DeepGym counts from when it asked for the sandbox. E2B retires it that much later, and up to
    a minute more if it was slow to come up."""
    box, _ = e2b
    box._expires_at = time.monotonic() + left
    assert box.exec('sleep 0.1; echo out; exit 3', timeout=30) == ExecResult(3, 'out\n')


def test_a_new_sandbox_gets_longer_than_e2bs_api_waits_for_its_daemon(
    e2b: tuple[object, Client], monkeypatch: pytest.MonkeyPatch
) -> None:
    """After 60 s the API hands over one whose daemon gives no answer. Then it can be judged."""
    box, client = e2b
    asked: list[dict[str, object]] = []
    create = lambda **options: asked.append(options) or client  # noqa: E731
    monkeypatch.setattr(sys.modules['e2b'].Sandbox, 'create', create)
    type(box)()
    assert asked[0]['request_timeout'] >= 75
