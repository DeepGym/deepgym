"""What E2B can lose besides a command, and may get twice: the command a sandbox boots with, a file
and a snapshot. Each is made once more when the sandbox answers again."""

from __future__ import annotations

import sys
import types
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from deepgym.exceptions import (
    SandboxDiedError,
    SandboxError,
    SandboxUnresponsiveError,
    TimeoutError,
    is_infrastructure_failure,
)
from tests.e2b_exec_support import (
    BAD_GATEWAY,
    CONTACT,
    NOT_FOUND,
    Client,
    StoppedError,
    UnreachableError,
    open_e2b,
    page,
)

_NO_ANSWER = UnreachableError(BAD_GATEWAY)


@pytest.fixture
def e2b(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[tuple[object, Client]]:
    """A sandbox that something of the policy has run in."""
    for box, client in open_e2b(monkeypatch, tmp_path):
        box.policy_ran = True
        sys.modules['e2b'].Sandbox.delete_snapshot = client.deleted.append
        yield box, client


def _boot(box: object) -> object:
    """The daemon of a sandbox that boots what *box* leaves."""
    with box.snapshot() as name:
        return type(box)(name)._daemon


def _snapshot(box: object) -> str:
    with box.snapshot() as name:
        return name


_CALLS: dict[str, Callable[[object], object]] = {
    'boot': _boot,
    'upload': lambda box: box.upload(b'x', '/tmp/x'),
    'snapshot': _snapshot,
}
_FILES = [(b'x', '/tmp/x'), (b'', '/tmp/y')]
_ALL = {**_CALLS, 'files': lambda box: box.upload_together(_FILES)}


class _Loses:
    """Has *client* lose *times* calls of one kind with *error*, and does something *before* each.
    *made* counts the calls of that kind, and *name* is the snapshot's."""

    def __init__(
        self,
        client: Client,
        kind: str,
        times: int,
        before: Callable[[int], None] = lambda _: None,
        error: BaseException = _NO_ANSWER,
    ) -> None:
        self.kind, self.left, self.before, self.made = kind, times, before, 0
        self.error, self.name = error, ''
        self._run = client.commands.run
        client.commands.run = self.run
        client.files.write = lambda path, content, **options: self.give('upload', None)
        client.files.write_files = self.files
        client.create_snapshot = self.snapshot

    def files(self, files: list[dict[str, object]], **options: object) -> None:
        assert [(file['data'], file['path']) for file in files] == _FILES  # all, each time
        assert options == {'user': 'root', 'request_timeout': 60}
        self.give('files', None)

    def snapshot(self, *, name: str, **options: object) -> object:
        self.name = name
        return self.give('snapshot', types.SimpleNamespace(snapshot_id='saved'))

    def give(self, kind: str, given: object) -> object:
        if kind == self.kind:
            self.made += 1
            if self.left:
                self.left -= 1
                self.before(self.made)
                raise self.error
        return given

    def run(self, script: str, **options: object) -> object:
        if options.get('background'):
            self.give('boot', None)
        return self._run(script, **options)


@pytest.mark.parametrize('call', _ALL)
def test_one_that_is_lost_is_made_again(e2b: tuple[object, Client], call: str) -> None:
    box, client = e2b
    lost = _Loses(client, call, 1)

    given = _ALL[call](box)

    expected = {'boot': '326', 'upload': None, 'snapshot': 'saved', 'files': True}
    assert given == expected[call] and lost.made == 2


@pytest.mark.parametrize('ran', [True, False], ids=['the policy ran', 'it did not'])
@pytest.mark.parametrize('replaced', ['never', 'before both', 'in between'])
@pytest.mark.parametrize('call', _CALLS)
def test_one_that_is_lost_twice(
    e2b: tuple[object, Client], call: str, replaced: str, ran: bool
) -> None:
    """It is the sandbox's doing if another daemon answers after the second, and else E2B's. Nothing
    is if nothing of the policy has run there, or where it boots from."""
    box, client = e2b
    box.policy_ran = ran

    def replace(made: int) -> None:
        client.daemon += replaced == ('before both' if made == 1 else 'in between')

    lost = _Loses(client, call, 2, replace)

    with pytest.raises((SandboxError, UnreachableError)) as failed:
        _CALLS[call](box)

    broke = replaced == 'in between' and ran
    assert lost.made == 2
    assert isinstance(failed.value, SandboxUnresponsiveError) is broke
    assert is_infrastructure_failure(failed.value) is not broke


_IN_PLACE = {
    'not found': lambda: StoppedError(NOT_FOUND),
    'a page': page,
    'a 404': lambda: sys.modules['e2b'].FileNotFoundException('404 page not found'),
    'no body': lambda: Exception('Body of the request is None'),
}
"""What E2B's front end can answer in place of a sandbox that runs. It does not find one while a
snapshot of it is taken, which goes on though E2B lost the answer."""


@pytest.mark.parametrize('answer', _IN_PLACE.values(), ids=_IN_PLACE)
@pytest.mark.parametrize('call', _ALL)
def test_one_that_e2bs_front_end_answered_is_made_again(
    e2b: tuple[object, Client], call: str, answer: Callable[[], Exception]
) -> None:
    """Once the sandbox answers, and not before."""
    box, client = e2b
    lost = _Loses(client, call, 1, error=answer())
    client.answers = [answer() for _ in range(5)]

    _ALL[call](box)

    assert lost.made == 2


@pytest.mark.parametrize(
    ('error', 'times'), [(_NO_ANSWER, 2), (PermissionError('a bug'), 1), (KeyboardInterrupt(), 1)]
)
def test_a_snapshot_without_an_answer_is_deleted_by_its_name(
    e2b: tuple[object, Client], error: BaseException, times: int
) -> None:
    """E2B may have made it."""
    box, client = e2b
    asked = _Loses(client, 'snapshot', times, error=error)

    with pytest.raises((type(error), SandboxError)):
        _snapshot(box)

    assert asked.made == times and client.deleted == [asked.name]


def test_a_snapshot_is_deleted_once(e2b: tuple[object, Client]) -> None:
    box, client = e2b
    _Loses(client, 'snapshot', 1)
    _snapshot(box)
    assert client.deleted == ['saved']


def test_only_a_snapshot_that_is_kept_counts(e2b: tuple[object, Client]) -> None:
    """Its name is E2B's to give again."""
    box, client = e2b
    _Loses(client, 'none', 0)
    with box.snapshot() as name:
        assert type(box)(name).policy_ran and not type(box)('another').policy_ran
    assert not type(box)(name).policy_ran


@pytest.mark.parametrize('answer', _IN_PLACE.values(), ids=_IN_PLACE)
@pytest.mark.parametrize('quiet', ['refused', 'left open'])
@pytest.mark.parametrize('works', [True, False])
@pytest.mark.parametrize('call', ['upload', 'files', 'snapshot'])
def test_a_sandbox_that_never_answers_again_is_waited_for(
    e2b: tuple[object, Client],
    monkeypatch: pytest.MonkeyPatch,
    call: str,
    works: bool,
    quiet: str,
    answer: Callable[[], Exception],
) -> None:
    """As for a command, and it is no timeout. Its daemon may answer, and yet run nothing."""
    box, client = e2b
    monkeypatch.setattr(sys.modules[CONTACT], 'UNREACHABLE_S', 0.8)
    box._works = lambda: works
    _Loses(client, call, 100, error=answer())
    client.answers = [_NO_ANSWER if quiet == 'refused' else 0.2] * 100

    with pytest.raises(SandboxError, match='is not reachable: E2B lost (a|some) ') as failed:
        _ALL[call](box)

    assert isinstance(failed.value, SandboxUnresponsiveError) is works
    assert is_infrastructure_failure(failed.value) is not works
    assert not isinstance(failed.value, TimeoutError)


@pytest.mark.parametrize('call', ['upload', 'snapshot'])
def test_a_bug_is_raised_at_once(e2b: tuple[object, Client], call: str) -> None:
    box, client = e2b
    made: list[None] = []

    def fail(*args: object, **options: object) -> None:
        made.append(None)
        raise PermissionError('a bug')

    client.files.write = client.create_snapshot = fail

    with pytest.raises(PermissionError):
        _CALLS[call](box)
    assert len(made) == 1


@pytest.mark.parametrize('call', ['upload', 'files', 'snapshot'])
def test_a_sandbox_that_stopped_died(e2b: tuple[object, Client], call: str) -> None:
    """Whether something of the policy has run in it or not."""
    box, client = e2b
    box.policy_ran = False
    _Loses(client, call, 1)
    client.answers, client.info = [_NO_ANSWER], 'paused'

    with pytest.raises(SandboxDiedError, match='stopped running') as failed:
        _ALL[call](box)
    assert not isinstance(failed.value, SandboxUnresponsiveError)


def test_a_daemon_that_lost_its_name_in_between_is_another(e2b: tuple[object, Client]) -> None:
    box, client = e2b

    def nameless(made: int) -> None:
        client.daemon = ''

    _Loses(client, 'upload', 2, nameless)

    with pytest.raises(SandboxUnresponsiveError, match='E2B lost a file twice'):
        box.upload(b'x', '/tmp/x')


def test_another_daemon_that_cost_nothing_is_not_held_against_a_later_command(
    e2b: tuple[object, Client],
) -> None:
    box, client = e2b
    client.daemon = 401
    _Loses(client, 'upload', 1)
    box.upload(b'x', '/tmp/x')
    client.plan = ['lost']

    with pytest.raises(SandboxError, match='may have run already') as failed:
        box.exec('true', timeout=30)

    assert not isinstance(failed.value, SandboxDiedError)
