"""An E2B sandbox that E2B's API calls running, but that lost a command. Once something of the
policy has run in it, it counts as one that died if another daemon answers. If the same one does,
that is a lost request, so no verdict. See test_e2b_silent.py for one that gives no answer, and
test_e2b_lost_calls.py for what else than a command E2B can lose."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from deepgym.exceptions import SandboxDiedError, SandboxUnresponsiveError
from deepgym.sandbox import error_result, policy_sandbox_failure
from deepgym.session import failure_result
from tests.e2b_exec_support import (
    BAD_GATEWAY,
    CONTACT,
    Client,
    UnreachableError,
    lost_in,
    open_touched,
)

_NO_ANSWER = UnreachableError(BAD_GATEWAY)


@pytest.fixture
def e2b(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[tuple[object, Client]]:
    yield from open_touched(monkeypatch, tmp_path)


@pytest.mark.parametrize('ran', [True, False], ids=['the policy ran', 'it did not'])
@pytest.mark.parametrize('replaced', [True, False])
@pytest.mark.parametrize(
    ('stream', 'command'),
    [
        ('drop:0.1', 'true'),
        ('drop:0.1', 'sleep 5'),
        ('lost', 'true'),  # its start is, and it never ran
        ('late', 'true'),  # its start is, and it did
        ('reset', 'sleep 5'),
    ],
)
def test_a_command_that_the_daemon_does_not_know(
    e2b: tuple[object, Client], stream: str, command: str, replaced: bool, ran: bool
) -> None:
    """E2B's daemon drops an exit code after 30 s, so not knowing a command shows nothing. If it is
    not the daemon that the sandbox booted with, that does, however short the silence."""
    box, client = e2b
    box.policy_ran, client.plan = ran, [stream]
    asked = client.commands.list

    def listed(**limit: float) -> list[object]:
        client.commands.list = asked
        for process in client.processes.values():
            process.stop()  # as it ended, or as its daemon took it along
        client.forgets = True
        client.daemon += replaced
        return asked(**limit)

    client.commands.list = listed

    lost = lost_in(box, command)

    assert str(lost).startswith('Lost a command in E2B sandbox')
    assert isinstance(lost, SandboxUnresponsiveError) is (replaced and ran)
    assert ('not the one that the sandbox booted with' in str(lost)) is replaced


def test_an_id_that_is_another_commands_now(e2b: tuple[object, Client]) -> None:
    box, client = e2b
    asked = client.commands.list
    client.commands.list = lambda **limit: [
        type(each)(pid=each.pid, args=['another command']) for each in asked(**limit)
    ]
    for daemon in (326, 327):
        client.plan, client.daemon = ['drop:0.1'], daemon
        lost = lost_in(box, 'sleep 5')
        assert 'belongs to another command now' in str(lost)
        assert isinstance(lost, SandboxUnresponsiveError) is (daemon == 327)


def test_the_daemon_is_asked_for_until_it_answers(e2b: tuple[object, Client]) -> None:
    """Whatever ends it may end the next one too."""
    box, client = e2b
    client.plan, client.answers = ['lost'], [None, _NO_ANSWER, 0.1, _NO_ANSWER]
    client.daemon = 401

    assert isinstance(lost_in(box, 'true'), SandboxUnresponsiveError)
    assert not client.answers


@pytest.mark.parametrize(
    ('booted', 'now', 'broke'),
    [
        (326, '', True),  # its shell says nothing of a parent
        (326, '"; exit 3 #', True),  # or fails
        ('', 326, False),  # it never did, so nothing can be compared
        ('', '', False),
    ],
)
def test_a_daemon_that_has_no_name(
    e2b: tuple[object, Client], booted: int | str, now: int | str, broke: bool
) -> None:
    """E2B answers, so the shell that named it at boot is another now, or its parent is."""
    box, client = e2b
    client.daemon = booted
    again = type(box)()
    again.policy_ran, client.plan, client.daemon = True, ['lost'], now

    assert isinstance(lost_in(again, 'true'), SandboxUnresponsiveError) is broke


@pytest.mark.parametrize(
    ('ends', 'started'),
    [('full', False), ('lost', False), ('late', True), ('drop:0', True), ('run', True)],
)
@pytest.mark.parametrize('told', [True, False])
def test_the_policy_ran_once_a_command_of_its_own_started(
    e2b: tuple[object, Client],
    monkeypatch: pytest.MonkeyPatch,
    ends: str,
    started: bool,
    told: bool,
) -> None:
    """Whether that has a result or not, and also if E2B lost its start and finds it running."""
    box, client = e2b
    monkeypatch.setattr(sys.modules[CONTACT], 'UNREACHABLE_S', 0.2)
    box.policy_ran, box.policy_next = False, told
    client.plan, client.forgets = [ends] * 100, True

    if ends == 'run':
        box.exec('true')
    else:
        lost_in(box, 'sleep 0.3')

    assert box.policy_ran is (told and started)


def test_it_is_a_judged_0_of_its_own_once_the_policy_acted() -> None:
    broke, stopped = SandboxUnresponsiveError('no answer'), SandboxDiedError('stopped')
    told = {'failure_kind': 'SandboxUnresponsiveError'}
    died = {'failure_kind': 'SandboxDiedError'}

    for acted, metrics in (
        (failure_result(broke, 'box'), told),
        (policy_sandbox_failure(broke).verifier_result, told),
        (failure_result(stopped, 'box'), died),
        (policy_sandbox_failure(stopped).verifier_result, died),
    ):
        assert (acted.score, acted.error_type) == (0, 'policy_sandbox_failure')
        assert acted.metrics == metrics
    assert failure_result(broke, 'box').has_verdict and not error_result(broke).has_verdict
