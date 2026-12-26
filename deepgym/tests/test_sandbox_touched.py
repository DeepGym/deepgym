"""A sandbox that a policy's code ran in. That code may be why a call into it fails, however the
error reads, so the failure is the provider's only while it says that the sandbox runs on."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from types import SimpleNamespace

import pytest

from deepgym.exceptions import (
    ActionError,
    SandboxDiedError,
    SandboxError,
    is_infrastructure_failure,
)
from deepgym.harbor.outcomes import grader_setup
from deepgym.sandboxes import Sandbox
from tests.provider_outages import client_error
from tests.test_sandboxes import provider_box


def _no_shell(sdk: SimpleNamespace) -> SimpleNamespace:
    """A disk or a process table that is full, or no shell: the command ends at once."""
    return SimpleNamespace(exit_code=126, stdout='', stderr='cannot fork')


def _daemon(sdk: SimpleNamespace) -> None:
    raise sdk.SandboxException('Code.INTERNAL: no user root')


def _nonsense(sdk: SimpleNamespace) -> None:
    raise json.JSONDecodeError('Expecting value', '<html>', 0)


@pytest.mark.parametrize('fail', [_no_shell, _daemon, _nonsense])
def test_a_grader_on_the_agents_disk_that_runs_no_command_is_a_judged_zero(
    fail: Callable[[object], object], monkeypatch: pytest.MonkeyPatch
) -> None:
    """E2B boots it from the agent's own machine: its disk, its memory and its services."""
    provider_box(monkeypatch, 'e2b')
    box: type[Sandbox] = sys.modules['deepgym.sandboxes.e2b.sandbox'].E2BSandbox
    sdk, deleted = sys.modules['e2b'], []
    machine = SimpleNamespace(
        sandbox_id='e2b-2',
        commands=SimpleNamespace(
            run=lambda script, **options: SimpleNamespace(pid=1, wait=lambda: fail(sdk))
        ),
        kill=lambda **options: deleted.append('e2b-2') or True,
    )
    monkeypatch.setattr(sdk.Sandbox, 'create', lambda **options: machine)

    with pytest.raises(ActionError), grader_setup(snapshot=True):
        box('the-agents-snapshot')
    with pytest.raises(Exception) as failed, grader_setup(snapshot=False):
        box()

    assert deleted == ['e2b-2', 'e2b-2']
    assert not is_infrastructure_failure(failed.value)


@pytest.fixture
def modal_box(monkeypatch: pytest.MonkeyPatch) -> Sandbox:
    """A Modal sandbox on a stand-in for its SDK, whose errors are told apart as the SDK's are."""
    box, _, _ = provider_box(monkeypatch, 'modal')
    for name in ('Error', 'SandboxTerminatedError'):
        kind = type(name, (Exception,), {})
        monkeypatch.setattr(sys.modules['modal'].exception, name, kind, raising=False)
    monkeypatch.setattr('time.sleep', lambda seconds: None)
    return box


@pytest.mark.parametrize('call', ['a command', 'a file'])
@pytest.mark.parametrize(
    ('news', 'died'),
    [
        ([None, None], False),
        ([137], True),
        ([None, 137], True),  # Modal says so a moment late
    ],
)
def test_a_connection_that_modals_client_lost(
    modal_box: Sandbox,
    call: str,
    news: list[int | None],
    died: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The client raises the error of the library under it then, which is none of Modal's. It is the
    provider's failure only while the sandbox runs on."""
    lost = client_error(monkeypatch, 'grpclib.exceptions', 'StreamTerminatedError')
    polls = iter(news)

    def fail(*args: object, **options: object) -> None:
        raise lost

    modal = modal_box._sandbox
    monkeypatch.setattr(modal, 'poll', lambda: next(polls), raising=False)
    if call == 'a command':
        monkeypatch.setattr(modal, 'exec', fail)
    else:
        monkeypatch.setattr(modal.filesystem, 'write_bytes', fail)

    with pytest.raises(SandboxDiedError if died else type(lost)) as failed:
        modal_box.exec('true') if call == 'a command' else modal_box.upload(b'x', '/opt/x')

    assert is_infrastructure_failure(failed.value) is not died
    assert not list(polls)  # it was asked as often as it takes


def test_a_command_that_failed_did_so_whatever_modal_says_of_the_sandbox(
    modal_box: Sandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail() -> None:
        raise SandboxError('no answer')

    printed = SimpleNamespace(read=lambda: '')
    failing = SimpleNamespace(stdout=printed, stderr=printed, wait=lambda: 1)
    monkeypatch.setattr(modal_box._sandbox, 'exec', lambda *args, **options: failing)
    monkeypatch.setattr(modal_box._sandbox, 'poll', fail, raising=False)

    assert modal_box.exec('false').exit_code == 1
