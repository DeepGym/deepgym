"""What Python's end deletes of what E2B still has of this process's (see test_e2b_python_ends.py
for that with E2B's own client)."""

from __future__ import annotations

import atexit
import importlib.util
import os
import sys
import types
from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.e2b_clock import Clock, time
from tests.e2b_exec_support import BAD_GATEWAY, UnreachableError, open_e2b
from tests.sdk_stubs import FAKE_KEY

_NO_ANSWER = UnreachableError(BAD_GATEWAY)


class Api:
    """E2B's API. ``there`` holds the labels of each sandbox it still has, by id; ``fails`` says how
    often deleting one by that name fails, and with what. Its listing ignores the query."""

    def __init__(self, box: object, clock: Clock) -> None:
        self.box, self.clock = box, clock
        self.leftovers = sys.modules[type(box).__module__].leftovers
        self.there: dict[str, dict | None] = {}
        self.fails: dict[str, list[BaseException]] = {}
        self.deleted: list[str] = []
        self.limits: list[float] = []
        self.page_limits: list[float] = []
        self.listed: list[float] = []
        self.takes = self.page_takes = 0.0
        sdk = sys.modules['e2b'].Sandbox
        sdk.list, sdk.kill, sdk.delete_snapshot = self._list, self._delete, self._delete

    def _list(self, *, query: types.SimpleNamespace) -> object:
        assert query.metadata == {self.leftovers.LABEL: self.leftovers._process()}
        self.listed.append(time.monotonic())
        there = self.there.items()
        pages = [[types.SimpleNamespace(sandbox_id=i, metadata=m)] for i, m in there] or [[]]
        for error in self.fails.pop('the listing', []):
            raise error

        def next_items(request_timeout: float) -> list[types.SimpleNamespace]:
            self.page_limits.append(request_timeout)
            time.sleep(self.page_takes)
            return pages.pop(0)

        class Pages:
            has_next = property(lambda self: bool(pages))

        Pages.next_items = staticmethod(next_items)
        return Pages()

    def _delete(self, name: str, *, request_timeout: float = 60) -> bool:
        self.limits.append(request_timeout)
        time.sleep(self.takes)
        if self.fails.get(name):
            raise self.fails[name].pop(0)
        self.deleted.append(name)
        return True

    def ours(self) -> dict[str, str]:
        return self.leftovers.asked()


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Api]:
    """After this process asked for one sandbox, which it still holds."""
    for box, client in open_e2b(monkeypatch, tmp_path):
        api = Api(box, client.clock)
        monkeypatch.setattr(api.leftovers, '_LISTED_S', 0)
        monkeypatch.setattr(api.leftovers.signal, 'signal', lambda *handler: None)
        yield api


def test_a_sandbox_that_nobody_holds_is_deleted(api: Api) -> None:
    """Of this process's only, whatever E2B lists. A fork remembers what its parent asked for."""
    api.there = {
        'lost': api.ours(),
        api.box.id: api.ours(),
        'of its parent': {**api.ours(), api.leftovers.LABEL: 'another'},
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
    parents = api.leftovers._process()
    monkeypatch.setattr(os, 'getpid', lambda: -1)
    assert api.leftovers._process() != parents
    api.leftovers._delete_the_rest()
    assert not api.listed
    assert api.ours()[api.leftovers.LABEL] == api.leftovers._process()
    api.leftovers._delete_the_rest()
    assert len(api.listed) == 1


def test_processes_with_the_same_number_leave_each_others_alone(api: Api) -> None:
    """As in two containers."""
    spec = importlib.util.find_spec(api.leftovers.__name__)
    other = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(other)
    atexit.unregister(other._delete_the_rest)
    api.there = {'theirs': other.asked(), 'lost': api.ours()}
    assert other._process() != api.leftovers._process()
    api.leftovers._delete_the_rest()
    assert api.deleted == ['lost']


@pytest.mark.parametrize('number', [None, 7], ids=['a copy', 'a fork with a number again'])
def test_what_another_process_with_the_same_label_asked_for_stays(
    api: Api, monkeypatch: pytest.MonkeyPatch, number: int | None
) -> None:
    """A copy of the machine with its memory has it too, and so has a fork that gets the number of
    one that ended. Each remembers only what it asked for itself."""
    if number:
        monkeypatch.setattr(os, 'getpid', lambda: number)
    before = set(api.leftovers._names)
    theirs = api.ours()
    monkeypatch.setattr(api.leftovers, '_names', before)
    api.there = {'theirs': theirs, 'lost': api.ours()}
    api.leftovers._delete_the_rest()
    assert theirs[api.leftovers.LABEL] == api.leftovers._process()
    assert api.deleted == ['lost']


def test_a_thread_that_goes_on_asking_does_not_hold_the_end_up(
    api: Api, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(api.leftovers, '_LISTED_S', 0.4)
    monkeypatch.setattr(api.leftovers, '_END_S', 0.8)

    def goes_on() -> None:
        while time.monotonic() - started < 3:
            time.sleep(0.05)
            api.ours()

    started = time.monotonic()
    api.clock.Thread(target=goes_on).start()
    api.leftovers._delete_the_rest()
    assert 0.8 <= time.monotonic() - started < 2


def test_what_a_daemon_thread_gets_meanwhile_is_held_by_nobody(
    api: Api, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It goes on while this waits, and can ask for one more."""
    monkeypatch.setattr(api.leftovers, '_LISTED_S', 0.4)
    api.there = {'open': api.ours(), 'made': api.ours()}
    api.leftovers.held.add('open')

    def goes_on() -> None:
        time.sleep(0.2)
        api.leftovers.held.add('made')
        api.ours()

    started = time.monotonic()
    api.clock.Thread(target=goes_on).start()
    api.leftovers._delete_the_rest()
    assert api.deleted == ['made'] and api.listed[0] - started >= 0.6


@pytest.mark.parametrize('what', ['the listing', 'one'])
def test_what_fails_is_named_and_the_rest_goes_on(
    api: Api, caplog: pytest.LogCaptureFixture, what: str
) -> None:
    api.leftovers._snapshots.add('kept')
    api.there = {'one': api.ours(), 'two': api.ours()}
    api.fails = {what: [UnreachableError(f'{BAD_GATEWAY} for the API key {FAKE_KEY}')]}
    api.leftovers._delete_the_rest()
    assert api.deleted == (['kept'] if what == 'the listing' else ['two', 'kept'])
    assert ('which sandboxes it still has' if what == 'the listing' else 'have one') in caplog.text
    assert BAD_GATEWAY in caplog.text and FAKE_KEY not in caplog.text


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


def test_each_page_of_the_listing_has_the_time_that_is_left(
    api: Api, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What was listed by then is deleted, as far as there is time for it."""
    monkeypatch.setattr(api.leftovers, '_END_S', 1)
    api.there, api.page_takes = {str(n): api.ours() for n in range(9)}, 0.3
    api.leftovers._delete_the_rest()
    assert len(api.page_limits) == 4
    for n, limit in enumerate(api.page_limits):
        assert 0 < limit <= 1 - 0.3 * n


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
    (limit,) = api.page_limits
    assert api.leftovers._END_S - waits - 0.3 < limit <= api.leftovers._END_S - waits
