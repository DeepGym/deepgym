"""An E2B sandbox that E2B's API calls running, but that gives no answer. It counts as one that died
if that goes on for as long as DeepGym waits, a fresh one works then, and something of the policy
has run in it. A silence that ends shows nothing."""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from deepgym.exceptions import (
    SandboxDiedError,
    SandboxError,
    SandboxUnresponsiveError,
    is_infrastructure_failure,
)
from deepgym.sandboxes.protocol import ExecResult
from tests.e2b_clock import time
from tests.e2b_exec_support import (
    BAD_GATEWAY,
    CONTACT,
    STREAM,
    Client,
    UnreachableError,
    grace,
    lost_in,
    open_touched,
)

_NO_ANSWER = UnreachableError(BAD_GATEWAY)


@pytest.fixture
def e2b(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[tuple[object, Client]]:
    yield from open_touched(monkeypatch, tmp_path)


def _never(box: object) -> Callable[[], bool]:
    """In place of a fresh sandbox, where none may be tried."""
    return lambda: pytest.fail('a fresh sandbox was tried')


@pytest.mark.parametrize(
    ('plan', 'answers'),
    [
        (['hung'], []),  # its start, until the SDK gives up
        (['lost'], [0.6]),
        (['drop:0.1'], [0.6]),
        (['drop:0.1'], [None, 0.6]),
        (['stall'], [0.6]),
        (['drop:0.1'], [_NO_ANSWER] * 12),  # as many as there are in a second
    ],
    ids=['the start', 'the search', 'the state', 'the exit code', 'the watch', 'a second of all'],
)
def test_a_request_that_hangs_shows_nothing(
    e2b: tuple[object, Client],
    monkeypatch: pytest.MonkeyPatch,
    plan: list[str],
    answers: list[float | Exception | None],
) -> None:
    """However long it does, while the same daemon answers the next one. No fresh sandbox is
    tried for it."""
    box, client = e2b
    grace(box, monkeypatch, 0.1)
    monkeypatch.setattr(sys.modules[STREAM], 'WATCH_S', 0.05)
    box._works, client.forgets = _never(box), True
    client.plan, client.answers = [*plan], [*answers]

    assert not isinstance(lost_in(box, 'true', timeout=0.8), SandboxDiedError)


def test_a_command_that_runs_on_through_the_silence_gives_its_result(
    e2b: tuple[object, Client],
) -> None:
    box, client = e2b
    box._works = _never(box)
    client.plan, client.answers = ['drop:0.1'], [_NO_ANSWER] * 6

    assert box.exec('sleep 1.2; echo out; exit 3', timeout=30) == ExecResult(3, 'out\n')


@pytest.mark.parametrize(
    ('plan', 'answers'),
    [
        (['drop:0.1'], []),
        (['lost'], [None]),  # it lists its commands, but does not even name its daemon
        (['full'] * 100, []),
        (['handles'] * 100, []),
    ],
    ids=['no answer at all', 'no other command', 'no room for one', 'no file handle for one'],
)
@pytest.mark.parametrize('works', [True, False, None])
@pytest.mark.parametrize('ran', [True, False], ids=['the policy ran', 'it did not'])
def test_a_sandbox_that_never_answers_again(
    e2b: tuple[object, Client],
    monkeypatch: pytest.MonkeyPatch,
    ran: bool,
    works: bool | None,
    plan: list[str],
    answers: list[None],
) -> None:
    """A fresh one is tried once, when the wait is over, if something of the policy has run: else it
    changes no verdict. A plain one, which shows that E2B works, tries none."""
    box, client = e2b
    monkeypatch.setattr(sys.modules[CONTACT], 'UNREACHABLE_S', 0.8)
    tried: list[bool | None] = []
    box.policy_ran = ran
    box._works = None if works is None else lambda: tried.append(works) or works
    client.plan, client.answers = [*plan], [*answers, *[_NO_ANSWER] * 100]

    lost = lost_in(box, 'sleep 5')

    assert 'is not reachable' in str(lost)
    assert isinstance(lost, SandboxUnresponsiveError) is (bool(works) and ran)
    assert len(tried) == (works is not None and ran)


@pytest.mark.parametrize(
    ('daemon', 'broke'), [(326, False), (401, True)], ids=['the same', 'another']
)
def test_one_that_answers_a_question_at_the_end(
    e2b: tuple[object, Client], monkeypatch: pytest.MonkeyPatch, daemon: int, broke: bool
) -> None:
    """E2B can come back at that moment, for the fresh sandbox and for this one. It can also lose
    a question."""
    box, client = e2b
    monkeypatch.setattr(sys.modules[CONTACT], 'UNREACHABLE_S', 0.5)

    def works() -> bool:
        client.answers[:], client.daemon = [_NO_ANSWER, _NO_ANSWER], daemon
        return True

    box._works, client.plan, client.answers = works, ['drop:0.1'], [_NO_ANSWER] * 100

    assert isinstance(lost_in(box, 'sleep 5'), SandboxUnresponsiveError) is broke


@pytest.mark.parametrize('ran', [True, False], ids=['the policy ran', 'it did not'])
def test_one_that_had_its_time_is_not_waited_for_again(
    e2b: tuple[object, Client], monkeypatch: pytest.MonkeyPatch, ran: bool
) -> None:
    """A run can still have many calls for it. Each fails as the first did, with a verdict, or with
    none, after one question."""
    box, client = e2b
    monkeypatch.setattr(sys.modules[CONTACT], 'UNREACHABLE_S', 0.5)
    tried: list[None] = []
    box.policy_ran, box._works = ran, lambda: tried.append(None) or True
    client.plan, client.answers = ['drop:0.1'], [_NO_ANSWER] * 100
    first = lost_in(box, 'sleep 5')
    client.answers, client.files.write = [_NO_ANSWER] * 9, lambda *args, **options: None

    calls = (lambda: box.exec('true'), lambda: box.upload(b'x', '/tmp/x'))
    for made, call in enumerate(calls, 1):
        started = time.monotonic()
        with pytest.raises(SandboxError) as again:
            call()
        assert time.monotonic() - started < 0.4
        assert type(again.value) is type(first) and str(again.value) == str(first)
        assert is_infrastructure_failure(again.value) is not ran
        assert len(client.answers) == (9 if ran else 9 - made)
    assert len(tried) == ran


@pytest.mark.parametrize('ran', [False, True], ids=['nothing of it ran', 'something runs'])
def test_one_that_answers_again_before_the_policy_ran_is_used_again(
    e2b: tuple[object, Client], monkeypatch: pytest.MonkeyPatch, ran: bool
) -> None:
    """With the daemon that it has then, which is not the policy's doing if nothing of it ran."""
    box, client = e2b
    monkeypatch.setattr(sys.modules[CONTACT], 'UNREACHABLE_S', 0.5)
    box.policy_ran, box._works = False, lambda: True
    client.plan, client.answers = ['drop:0.1'], [_NO_ANSWER] * 100
    lost_in(box, 'sleep 5')
    client.answers, client.daemon, asked = [None, _NO_ANSWER], 401, len(client.processes)
    box.policy_ran = ran  # a command of the policy's can run beside one of DeepGym's own

    for made in (1, 2):
        assert box.exec('echo out') == ExecResult(0, 'out\n')
        assert len(client.processes) == asked + 1 + made  # one question, before the first
    assert client.answers.pop() is _NO_ANSWER

    box.policy_ran, client.plan = True, ['lost']
    assert isinstance(lost_in(box, 'true'), SandboxUnresponsiveError) is ran


def test_the_time_it_had_before_the_policy_ran_is_no_measurement(
    e2b: tuple[object, Client], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A command of the policy's can run beside one of DeepGym's own."""
    box, client = e2b
    monkeypatch.setattr(sys.modules[CONTACT], 'UNREACHABLE_S', 0.5)
    box.policy_ran = False
    client.plan, client.answers = ['drop:0.1'], [_NO_ANSWER] * 100
    lost_in(box, 'sleep 5')

    box.policy_ran = True

    assert not isinstance(lost_in(box, 'true'), SandboxDiedError)


def test_once_the_policy_has_run_each_command_is_waited_for_while_e2b_is_down(
    e2b: tuple[object, Client], monkeypatch: pytest.MonkeyPatch
) -> None:
    """E2B may be back while the next one is waited for."""
    box, client = e2b
    monkeypatch.setattr(sys.modules[CONTACT], 'UNREACHABLE_S', 0.5)
    box._works = lambda: False
    client.plan, client.answers = ['drop:0.1'], [_NO_ANSWER] * 100
    assert not isinstance(lost_in(box, 'sleep 5'), SandboxDiedError)

    client.plan, client.answers = ['drop:0.1'], [_NO_ANSWER] * 3

    assert box.exec('sleep 0.3; echo out') == ExecResult(0, 'out\n')


@pytest.mark.parametrize(
    ('plan', 'answers'),
    [(['drop:0'], []), (['lost', 'drop:0'], [None, None])],
    ids=['at the first', 'at the second'],
)
def test_one_that_falls_silent_at_its_boot_command_is_waited_for_once(
    e2b: tuple[object, Client],
    monkeypatch: pytest.MonkeyPatch,
    plan: list[str],
    answers: list[None],
) -> None:
    """That is sent again only if the sandbox answers."""
    box, client = e2b
    monkeypatch.setattr(sys.modules[CONTACT], 'UNREACHABLE_S', 1)
    monkeypatch.setattr(sys.modules[type(box).__module__], '_works', lambda: True)
    client.plan, client.answers = [*plan], [*answers, *[_NO_ANSWER] * 1000]
    client.kill = lambda **options: None
    started = time.monotonic()
    with pytest.raises(SandboxError, match='is not reachable') as silent:
        type(box)()
    assert 1 <= time.monotonic() - started < 1.9
    assert is_infrastructure_failure(silent.value)


def test_one_whose_daemon_was_replaced_is_asked_again(e2b: tuple[object, Client]) -> None:
    box, client = e2b
    client.plan, client.daemon = ['lost'], 401
    assert isinstance(lost_in(box, 'true'), SandboxUnresponsiveError)
    assert box.exec('echo out', timeout=30) == ExecResult(0, 'out\n')


def test_a_plain_sandbox_tries_no_other(e2b: tuple[object, Client]) -> None:
    box, _ = e2b
    assert type(box)()._works is not None and type(box)(lifetime_s=120)._works is None


@pytest.mark.parametrize('ends', ['works', 'fails', 'is interrupted'])
def test_e2b_works_if_a_plain_sandbox_does(
    e2b: tuple[object, Client], monkeypatch: pytest.MonkeyPatch, ends: str
) -> None:
    """It lives two minutes, and is deleted at once, however it ends."""
    box, _ = e2b
    module = sys.modules[type(box).__module__]
    monkeypatch.undo()  # the stand-in's answer to the question
    done: list[object] = []

    class Plain:
        def __init__(self, **options: object) -> None:
            done.append(options)

        def exec(self, command: str, *, timeout: float) -> ExecResult:
            if ends == 'is interrupted':
                raise KeyboardInterrupt
            return ExecResult(int(ends == 'fails'), '')

        def delete(self) -> None:
            done.append('deleted')

    monkeypatch.setattr(module, 'E2BSandbox', Plain)

    if ends == 'is interrupted':
        with pytest.raises(KeyboardInterrupt):
            module._works()
    else:
        assert module._works() is (ends == 'works')
    assert done == [{'lifetime_s': 120}, 'deleted']
