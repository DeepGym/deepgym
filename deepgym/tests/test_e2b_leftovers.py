"""What Python's end deletes of what E2B still has of this process's (see test_e2b_python_ends.py
for that with E2B's own client)."""

from __future__ import annotations

import os
import sys
import time
import types
from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.e2b_exec_support import BAD_GATEWAY, UnreachableError, open_e2b

_NO_ANSWER = UnreachableError(BAD_GATEWAY)


class Api:
    """E2B's API. ``there`` holds the labels of each sandbox it still has, by id; ``fails`` says how
    often deleting one by that name fails, and with what. Its listing ignores the query."""

    def __init__(self, box: object) -> None:
        self.box = box
        self.leftovers = sys.modules[type(box).__module__].leftovers
        self.there: dict[str, dict | None] = {}
        self.fails: dict[str, list[BaseException]] = {}
        self.deleted: list[str] = []
        self.limits: list[float] = []
        self.listed: list[float] = []
        self.takes = 0.0
        sdk = sys.modules['e2b'].Sandbox
        sdk.list, sdk.kill, sdk.delete_snapshot = self._list, self._delete, self._delete

    def _list(self, *, query: types.SimpleNamespace, request_timeout: float) -> object:
        assert query.metadata == self.ours() and 0 < request_timeout <= self.leftovers._END_S
        self.listed.append(time.monotonic())
        self.listing_limit = request_timeout
        pages = [[types.SimpleNamespace(sandbox_id=i, metadata=m)] for i, m in self.there.items()]
        for error in self.fails.pop('the listing', []):
            raise error

        class Pages:
            has_next = property(lambda self: bool(pages))
            next_items = staticmethod(lambda: pages.pop(0))

        return Pages()

    def _delete(self, name: str, *, request_timeout: float = 60) -> bool:
        self.limits.append(request_timeout)
        time.sleep(self.takes)
        if self.fails.get(name):
            raise self.fails[name].pop(0)
        self.deleted.append(name)
        return True

    def ours(self) -> dict[str, str]:
        return {self.leftovers.LABEL: self.leftovers._process()}


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Api]:
    """After this process asked for one sandbox, which it still holds."""
    for box, _ in open_e2b(monkeypatch, tmp_path):
        api = Api(box)
        monkeypatch.setattr(api.leftovers, '_LISTED_S', 0)
        monkeypatch.setattr(api.leftovers.signal, 'signal', lambda *handler: None)
        yield api


def test_a_sandbox_that_nobody_holds_is_deleted(api: Api) -> None:
    """Of this process's only, whatever E2B lists."""
    api.there = {
        'lost': api.ours(),
        api.box.id: api.ours(),
        'of another process': {api.leftovers.LABEL: 'another'},
        'of a stranger': None,
    }
    api.leftovers._delete_the_rest()
    assert api.deleted == ['lost']


def test_a_sandbox_that_a_caller_closed_is_deleted_if_e2b_kept_it(api: Api) -> None:
    api.box._sandbox.kill = lambda **options: api._delete(api.box.id, **options)
    api.there, api.fails = {api.box.id: api.ours()}, {api.box.id: [_NO_ANSWER]}
    assert api.box.delete() is False
    api.leftovers._delete_the_rest()
    assert api.deleted == [api.box.id]


@pytest.mark.parametrize(
    'fails', [[_NO_ANSWER, _NO_ANSWER], [KeyboardInterrupt()]], ids=['it failed twice', 'Ctrl-C']
)
def test_a_snapshot_is_deleted_after_the_sandboxes(api: Api, fails: list[BaseException]) -> None:
    """E2B refuses that while a sandbox runs from it. One that was deleted is not tried again."""
    api.leftovers.delete_snapshot('deleted')
    api.there, api.fails = {'lost': api.ours()}, {'kept': fails}
    try:
        api.leftovers.delete_snapshot('kept')
    except KeyboardInterrupt:
        pass

    api.leftovers._delete_the_rest()

    assert api.deleted == ['deleted', 'lost', 'kept']


def test_a_process_that_asked_for_no_sandbox_asks_nothing(
    api: Api, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Such as a fork of one that did, which has a label of its own."""
    parents = api.ours()
    monkeypatch.setattr(os, 'getpid', lambda: -1)
    assert api.ours() != parents
    api.leftovers._delete_the_rest()
    assert not api.listed
    assert api.leftovers.asked() == api.ours()
    api.leftovers._delete_the_rest()
    assert len(api.listed) == 1


@pytest.mark.parametrize('what', ['the listing', 'one'])
def test_what_fails_is_named_and_the_rest_goes_on(
    api: Api, caplog: pytest.LogCaptureFixture, what: str
) -> None:
    api.leftovers._snapshots.add('kept')
    api.there = {'one': api.ours(), 'two': api.ours()}
    api.fails = {what: [_NO_ANSWER]}
    api.leftovers._delete_the_rest()
    assert api.deleted == (['kept'] if what == 'the listing' else ['two', 'kept'])
    assert ('which sandboxes it still has' if what == 'the listing' else 'have one') in caplog.text


def test_it_ends_on_time(
    api: Api, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """What there was no time for is named."""
    monkeypatch.setattr(api.leftovers, '_END_S', 0.5)
    api.there, api.takes = {str(n): api.ours() for n in range(9)}, 0.2
    started = time.monotonic()
    api.leftovers._delete_the_rest()
    assert time.monotonic() - started < 1
    assert api.limits == sorted(api.limits, reverse=True) and 0 < api.limits[-1] < 0.5
    assert len(api.limits) == 3 and caplog.text.count('0.5 s were over') == 6


@pytest.mark.parametrize(('ago', 'waits'), [(0, 0.4), (1, 0)], ids=['just now', 'long ago'])
def test_a_sandbox_asked_for_just_now_gets_time_to_be_listed(
    api: Api, monkeypatch: pytest.MonkeyPatch, ago: float, waits: float
) -> None:
    """Out of the time that all of it has. The last one counts, whenever others were asked for."""
    monkeypatch.setattr(api.leftovers, '_LISTED_S', 0.4)
    api.leftovers._asked[api.leftovers._process()] -= 9
    api.leftovers.asked()
    api.leftovers._asked[api.leftovers._process()] -= ago
    started = time.monotonic()
    api.leftovers._delete_the_rest()
    assert waits <= api.listed[0] - started < waits + 0.3
    assert api.leftovers._END_S - waits - 0.3 < api.listing_limit <= api.leftovers._END_S - waits
