"""An interrupt on the host during a CLI run reaches the caller, and nothing is graded."""

import asyncio
import logging
import shlex
from typing import Literal

import pytest

from deepgym import cli_relay_retry, cli_runtime, json_redaction
from deepgym.agents.base import Budget, play_episode
from deepgym.agents.cli import ClaudeCodeAgent
from deepgym.exceptions import SandboxExpiredError
from deepgym.models import MultiTurnEnvironment
from deepgym.sandboxes import ExecResult
from deepgym.session import SandboxBackend, Session
from tests.test_cli_runtime import _session, request
from tests.test_sandboxes import _USERS, FakeSandbox


class OtherStop(BaseException):
    """A library's own way to stop a host, kept outside ``Exception`` as Python's are."""


# What stops a host: Ctrl-C, an exit (from a SIGTERM handler, say), a cancelled call, or
# whatever else is raised outside ``Exception`` to stop it.
INTERRUPTS = [KeyboardInterrupt, SystemExit, asyncio.CancelledError, OtherStop]
Point = Literal['staging', 'poll', 'output']  # where in a run the host is stopped
STAGING = 'mkdir -m 700 /opt/deepgym-staging/cli-'  # a run's first command
GONE = {'data': '', 'status': None, 'alive': False, 'started': True}
DONE = GONE | {'status': {'exit_code': 0, 'stop_reason': None}}
CONTAINMENT = 'Agent containment cleanup failed: ConnectionError'
TRANSPORT = 'CLI transport cleanup failed: ConnectionError'
STAGED_KEY = 'CLI credential staging cleanup failed: ConnectionError'
EVERY_STEP = f'{CONTAINMENT}; {TRANSPORT}; {STAGED_KEY}'


def backend_ended_by(
    monkeypatch: pytest.MonkeyPatch,
    ending: type[BaseException] = KeyboardInterrupt,
    *,
    at: Point = 'poll',
    unanswered: str | None = '',
) -> SandboxBackend:
    """Return a backend whose host raises *ending* at one point of a CLI run.

    The point is the run's first command, which stages it before anything is launched, the
    first poll, or after the supervisor's last status, while the host reads the run's
    output. From then on no command that holds *unanswered* is answered: every command by
    default (the network went with the host), none when it is None.
    """
    backend = SandboxBackend(FakeSandbox(False, [_USERS]))
    answered, ended = backend.exec_trusted, []

    def end(*args: object) -> None:
        ended.append(True)
        raise ending

    def execute(command: str, timeout: int) -> ExecResult:
        if ended and unanswered is not None and unanswered in command:
            raise ConnectionError('network is down')
        if at == 'staging' and STAGING in command:
            end()
        return answered(command, timeout)

    def poll(*args: object) -> dict:
        if at == 'poll' and not ended:
            end()
        return DONE if at == 'output' else GONE  # GONE also answers the cleanup's own poll

    monkeypatch.setattr(backend, 'exec_trusted', execute)
    monkeypatch.setattr(cli_runtime, '_poll', poll)
    if at == 'output':  # once: a failed run reads its output again, and that is not stopped
        read = json_redaction.redact_output
        monkeypatch.setattr(
            json_redaction, 'redact_output', lambda *a: read(*a) if ended else end()
        )
    return backend


@pytest.mark.parametrize('interrupt', INTERRUPTS)
def test_an_interrupt_is_not_replaced_by_a_cleanup_that_fails(
    interrupt: type[BaseException],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    session = _session(backend_ended_by(monkeypatch, interrupt))

    with caplog.at_level(logging.WARNING), pytest.raises(interrupt):
        session.run_cli(request(timeout=None), lambda event: None)

    logged = f'Interrupted CLI run on fake: {EVERY_STEP}'
    assert caplog.record_tuples == [('deepgym.cli_runtime', logging.WARNING, logged)]
    assert not session.score().has_verdict


@pytest.mark.parametrize(
    ('at', 'unanswered', 'logged'),
    [
        ('poll', None, []),
        ('poll', 'rm -rf', [f'Interrupted CLI run on fake: {STAGED_KEY}']),
        # Nothing was launched, or the supervisor is done: no transport is cleaned up.
        ('staging', '', [f'Interrupted CLI run on fake: {CONTAINMENT}; {STAGED_KEY}']),
        ('output', '', [f'Interrupted CLI run on fake: {CONTAINMENT}; {STAGED_KEY}']),
    ],
    ids=['cleanup-works', 'one-step-fails', 'before-the-launch', 'after-the-last-status'],
)
def test_an_interrupt_logs_the_cleanup_steps_that_failed(
    at: Point,
    unanswered: str | None,
    logged: list[str],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    session = _session(backend_ended_by(monkeypatch, at=at, unanswered=unanswered))

    with caplog.at_level(logging.WARNING), pytest.raises(KeyboardInterrupt):
        session.run_cli(request(timeout=None), lambda event: None)

    assert caplog.messages == logged
    assert not session.score().has_verdict


def test_an_interrupted_run_sends_its_cleanup_poll_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(cli_relay_retry, 'RETRY_S', 1)  # a poll sent again fails in a second
    backend = SandboxBackend(FakeSandbox(False, [_USERS]))
    answered, polls = backend.exec_trusted, []

    def execute(command: str, timeout: int) -> ExecResult:
        if shlex.quote(cli_runtime._POLL) not in command:
            return answered(command, timeout)
        polls.append(command)
        if len(polls) == 1:
            raise KeyboardInterrupt
        raise ConnectionError('network is down')  # only for the polls: the stop request lands

    monkeypatch.setattr(backend, 'exec_trusted', execute)
    with caplog.at_level(logging.WARNING), pytest.raises(KeyboardInterrupt):
        _session(backend).run_cli(request(timeout=None), lambda event: None)

    assert caplog.messages == [f'Interrupted CLI run on fake: {TRANSPORT}']
    assert len(polls) == 2  # the poll the interrupt stopped, then the cleanup's, once


@pytest.mark.parametrize(
    ('ending', 'raised', 'message'),
    [
        (RuntimeError, cli_runtime.CliExecutionError, EVERY_STEP),  # the cleanup's failures
        (SandboxExpiredError, SandboxExpiredError, ''),  # the run keeps that ending
    ],
    ids=['an-error', 'the-end-of-the-lifetime'],
)
def test_a_run_that_an_error_ends_is_not_logged_as_interrupted(
    ending: type[Exception],
    raised: type[Exception],
    message: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    session = _session(backend_ended_by(monkeypatch, ending))

    with caplog.at_level(logging.WARNING), pytest.raises(raised, match=f'^{message}$'):
        session.run_cli(request(timeout=None), lambda event: None)

    assert caplog.messages == []


@pytest.mark.parametrize('interrupt', INTERRUPTS)
def test_a_cli_agent_episode_that_is_interrupted_is_not_graded(
    interrupt: type[BaseException], monkeypatch: pytest.MonkeyPatch
) -> None:
    environment = MultiTurnEnvironment(
        task='task',
        final_verifier_code='print(1)',
        cli_provider_egress=True,
        allowed_actions=frozenset({'cli'}),
    )
    session = Session(environment, backend_ended_by(monkeypatch, interrupt))
    agent = ClaudeCodeAgent(model='m', api_key='test-key', allow_model_credentials=True)

    with pytest.raises(interrupt):
        play_episode(session, agent, task='task', budget=Budget())

    assert not session.score().has_verdict
