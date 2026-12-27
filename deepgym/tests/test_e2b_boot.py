"""A sandbox that E2B makes and then gives no news of. Its boot is waited for once, for as long as
any command. A fresh one is tried only where that can change the verdict."""

from __future__ import annotations

import json
import sys
import types
from collections.abc import Callable, Iterator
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
    open_e2b,
    page,
)

_NEWS: dict[str, tuple[str, Callable[[], Exception | float]]] = {
    'a 500': ('page', page),
    'a 502': ('lost', lambda: UnreachableError(BAD_GATEWAY)),
    'a web page': ('page', lambda: json.JSONDecodeError('Expecting value', '<html>', 0)),
    'silence': ('hung', lambda: 0.2),
}
"""What E2B says to each request: how the stand-in starts a command then, and its answer to any
question."""
_ALONE_OR_NOT = pytest.mark.parametrize(
    'works', [True, False], ids=['only this one is down', 'E2B is down']
)


class Boots:
    """Boots sandboxes on the stand-in client. ``tried`` notes each fresh one that DeepGym tries to
    compare with."""

    def __init__(self, box: object, client: Client, monkeypatch: pytest.MonkeyPatch) -> None:
        self.box, self.client, self.tried = box, client, []
        self.works, box._works = True, self._try
        monkeypatch.setattr(sys.modules[type(box).__module__], '_works', self._try)
        monkeypatch.setattr(sys.modules[CONTACT], 'UNREACHABLE_S', 1.5)
        monkeypatch.setattr(sys.modules[RECOVERY], '_START_S', 0.3)
        client.kill = lambda **options: None
        client.create_snapshot = lambda **options: types.SimpleNamespace(snapshot_id='saved')
        sys.modules['e2b'].Sandbox.delete_snapshot = client.deleted.append

    def _try(self) -> bool:
        self.tried.append(self.works)
        return self.works

    def goes_dark(self, news: str, answers: int = 1000) -> None:
        """E2B says *news* to the next start, and to as many *answers*."""
        start, said = _NEWS[news]
        self.client.plan, self.client.answers = [start], [said() for _ in range(answers)]

    def fails(self, template: str | None = None) -> SandboxError:
        """The error of a boot, which is waited for once."""
        started = time.monotonic()
        with pytest.raises(SandboxError, match='is not reachable') as failed:
            type(self.box)(template)
        assert 1.5 <= time.monotonic() - started < 2.9
        return failed.value


@pytest.fixture
def boots(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Boots]:
    for box, client in open_e2b(monkeypatch, tmp_path):
        yield Boots(box, client, monkeypatch)


@_ALONE_OR_NOT
@pytest.mark.parametrize('news', _NEWS)
def test_a_boot_without_news_tries_no_fresh_one(boots: Boots, news: str, works: bool) -> None:
    boots.works = works
    boots.goes_dark(news)

    failed = boots.fails()

    assert is_infrastructure_failure(failed) and not boots.tried


@_ALONE_OR_NOT
@pytest.mark.parametrize('news', _NEWS)
def test_a_grader_from_the_agents_snapshot_is_compared_once(
    boots: Boots, news: str, works: bool
) -> None:
    """The sandbox is to blame if a fresh one works."""
    boots.works, boots.box.policy_ran = works, True
    with boots.box.snapshot() as name:
        boots.goes_dark(news)
        failed = boots.fails(name)

    assert isinstance(failed, SandboxUnresponsiveError) is works
    assert is_infrastructure_failure(failed) is not works
    assert boots.tried == [works]


@pytest.mark.parametrize('news', _NEWS)
def test_a_boot_that_is_lost_once_works_the_second_time(boots: Boots, news: str) -> None:
    boots.goes_dark(news, answers=3)

    box = type(boots.box)()

    assert box.exec('echo out') == ExecResult(0, 'out\n') and not boots.tried


@pytest.mark.parametrize(
    ('start', 'counts'), [('drop:0.1', True), ('lost', False)], ids=['it started', 'who knows']
)
def test_the_policys_first_command_counts_from_its_start(
    boots: Boots, start: str, counts: bool
) -> None:
    box, client = boots.box, boots.client
    box.policy_next = True
    client.plan, client.answers = [start], [UnreachableError(BAD_GATEWAY)] * 1000

    with pytest.raises(SandboxError, match='is not reachable') as failed:
        box.exec('sleep 5')

    assert isinstance(failed.value, SandboxUnresponsiveError) is counts
    assert boots.tried == [True] * counts
