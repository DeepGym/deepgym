"""Calls the sandbox provider loses, end to end on this machine: E2B's layer raises for a
command whose start it lost and then cannot find running, so it may have run, and a file call
fails as a proxy that ends its connection makes it fail. The host relay sends its own call
again and the CLI gets one answer, and the host sends a lost poll again, with the relay's part
or without; the agent's and the grader's commands are never sent again, and their run has no
verdict."""

import json
import logging
import re
import shlex
import socket
import threading
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from deepgym import cli_relay_retry, cli_runtime
from deepgym.cli_relay_exchange import _READ
from deepgym.cli_runtime import CliExecutionError
from deepgym.exceptions import SandboxError, is_infrastructure_failure
from deepgym.models import Action, Environment
from deepgym.sandboxes import ExecResult
from deepgym.session import SandboxBackend, Session, failure_result
from deepgym.session_env import as_session_env
from deepgym.traces import load_trace
from tests.cli_relay_stand_ins import (
    SENT,
    Disk,
    Local,
    Upstream,
    exchange,
    json_answer,
    running_relay,
)
from tests.e2b_exec_support import dropped, open_e2b
from tests.test_cli_relay_retry import _Clock
from tests.test_cli_runtime import _eventually, request
from tests.test_sandboxes import _USERS, FakeSandbox
from tests.test_traces_agents import make_trace

Lose = Callable[[], Exception]
# Whether the provider loses a command, given it and the relay folder's files before and after.
Picks = Callable[[str, set[str], set[str]], bool]


_IN_A = pytest.mark.parametrize('lost', ['a sound sandbox', 'a broken one'], indirect=True)


@pytest.fixture
def lost(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Iterator[Lose]:
    """Return a new error, each call, as E2B's layer raises it for a command it lost, in a sandbox
    that is broken if asked for: the policy ran in it, and another daemon answers now."""
    opened = open_e2b(monkeypatch, tmp_path / 'e2b')
    box, client = next(opened)
    box.policy_ran = getattr(request, 'param', '') == 'a broken one'
    client.daemon += box.policy_ran
    lock = threading.Lock()

    def lose() -> Exception:
        with lock, pytest.raises(SandboxError, match='may have run already') as raised:
            client.plan = ['lost']
            box.exec('true', timeout=30)
        return raised.value

    yield lose
    next(opened, None)


class _Lossy(Local):
    """The run's sandbox on this machine, whose provider loses each command *picks* names,
    with *lose*'s error: after the command ran if *ran*, else before it started."""

    def __init__(self, folder: Path, lose: Lose, picks: Picks, ran: bool) -> None:
        super().__init__()
        self._relay, self._lose, self._picks, self._ran = folder / 'relay', lose, picks, ran
        self._lock = threading.Lock()
        self.losses = 0

    def exec_trusted(self, command: str, timeout: int) -> ExecResult:
        before = self._files()
        if not self._ran:
            self._lost(command, before, before)
        done = super().exec_trusted(command, timeout)
        if self._ran:
            self._lost(command, before, self._files())
        return done

    def _lost(self, command: str, before: set[str], after: set[str]) -> None:
        with self._lock:
            if not self._picks(command, before, after):
                return
            self.losses += 1
        raise self._lose()

    def _files(self) -> set[str]:
        return {path.name for path in self._relay.glob('*')}


def _once(picks: Picks) -> Picks:
    """*picks*, for the first command it names only."""
    named: list[str] = []

    def first(command: str, before: set[str], after: set[str]) -> bool:
        if named or not picks(command, before, after):
            return False
        named.append(command)
        return True

    return first


def _reads(command: str, before: set[str], after: set[str]) -> bool:
    return _READ in command


def _polls(command: str, before: set[str], after: set[str]) -> bool:
    return '_relay_poll(' in command


def _claims(command: str, before: set[str], after: set[str]) -> bool:
    """A poll that claimed a request."""
    return _polls(command, before, after) and any(n.endswith('.taken') for n in after - before)


def _deletes(command: str, before: set[str], after: set[str]) -> bool:
    """A poll that deleted a request the host had read."""
    return _polls(command, before, after) and any(n.endswith('.taken') for n in before - after)


def _one_answer(answer: bytes, upstream: Upstream) -> bool:
    """Whether the CLI got one answer, the model API's, to the one call it sent."""
    whole = answer.startswith(b'HTTP/1.1 200 OK') and answer.endswith(b'{"id":"msg_1"}')
    return whole and answer.count(b'HTTP/1.1') == 1 and len(upstream.requests) == 1


_LOSSES = {
    'read-before-it-started': (_reads, False),
    'read-after-it-ran': (_reads, True),
    'claim-after-it-ran': (_claims, True),
    'delete-after-it-ran': (_deletes, True),
}


@_IN_A
@pytest.mark.parametrize('loss', _LOSSES.values(), ids=_LOSSES)
def test_a_relay_command_e2b_lost_is_sent_again_and_the_cli_gets_one_answer(
    tmp_path, serve, caplog, lost, loss
) -> None:
    caplog.set_level(logging.WARNING)
    picks, ran = loss
    upstream = serve(json_answer())
    sandbox = _Lossy(tmp_path, lost, _once(picks), ran)
    with running_relay(upstream.url, tmp_path, sandbox) as (port, _):
        answer = exchange(port, SENT)
        assert _eventually(lambda: sandbox.losses == 1)
    assert _one_answer(answer, upstream) and sandbox.ended is None
    said = 'again: the sandbox provider lost it (Sandbox(Unresponsive)?Error: Lost a command'
    assert re.search(said.replace('(', r'\(', 1), caplog.text)


class _Drops(Disk):
    """A sandbox where the first relay frame lands, and then its upload fails as a proxy that
    ends its connection makes it fail."""

    def __init__(self) -> None:
        super().__init__()
        self.drops = 0

    def upload(self, content: bytes, path: str) -> None:
        super().upload(content, path)
        if '/relay/' in path and not self.drops:
            self.drops += 1
            raise dropped()


def test_a_frame_lost_after_it_landed_is_sent_again_and_the_cli_gets_one_answer(
    tmp_path, serve, caplog
) -> None:
    caplog.set_level(logging.WARNING)
    upstream = serve(json_answer())
    sandbox = Local()
    sandbox._sandbox = _Drops()
    with running_relay(upstream.url, tmp_path, sandbox) as (port, _):
        answer = exchange(port, SENT)
    assert sandbox._sandbox.drops == 1
    assert _one_answer(answer, upstream) and sandbox.ended is None
    assert 'Sending frame 0 of request 0 again' in caplog.text


@pytest.fixture
def a_second(monkeypatch: pytest.MonkeyPatch) -> None:
    """How long a call that the provider lost is sent again. Only the waits before that count, not
    how long a busy machine takes for the call."""
    monkeypatch.setattr(cli_relay_retry, 'RETRY_S', 1)
    monkeypatch.setattr(cli_relay_retry, 'time', _Clock())


@pytest.mark.usefixtures('a_second')
@pytest.mark.parametrize(
    ('lost', 'verdict'), [('a sound sandbox', False), ('a broken one', True)], indirect=['lost']
)
@pytest.mark.parametrize('picks', [_reads, _polls], ids=['read', 'poll'])
def test_a_relay_command_e2b_keeps_losing_ends_the_run_naming_the_window(
    tmp_path, serve, lost, verdict, picks
) -> None:
    sandbox = _Lossy(tmp_path, lost, picks, False)
    with running_relay(serve(json_answer()).url, tmp_path, sandbox) as (port, _):
        with socket.create_connection(('127.0.0.1', port), timeout=60) as cli:
            cli.sendall(SENT)
            assert _eventually(lambda: sandbox.ended is not None)
    assert 'a call it lost is sent again for up to 1 s' in str(sandbox.ended)
    assert sandbox.losses > 1  # sent again before the window ran out
    # Without a verdict where it is the provider's transport.
    assert is_infrastructure_failure(sandbox.ended) is not verdict


@_IN_A
def test_a_run_sends_a_poll_e2b_lost_again_without_the_relay(monkeypatch, lost) -> None:
    backend = SandboxBackend(FakeSandbox(False, [_USERS]))
    run, polls = backend.exec_trusted, []
    ended = {'exit_code': 0, 'stop_reason': None}
    packet = {'data': '', 'status': ended, 'alive': False, 'started': True}

    def execute(command: str, timeout: int) -> ExecResult:
        if shlex.quote(cli_runtime._POLL) not in command:
            return run(command, timeout)
        polls.append(command)
        if len(polls) == 1:
            raise lost()
        return ExecResult(0, json.dumps(packet))

    monkeypatch.setattr(backend, 'exec_trusted', execute)
    assert backend.run_cli(request(), lambda event: None).exit_code == 0
    assert polls == [polls[0]] * 2  # the poll E2B lost, and the same poll again


@pytest.mark.usefixtures('a_second')
@pytest.mark.parametrize(
    ('lost', 'metrics'),
    [
        ('a sound sandbox', None),
        ('a broken one', {'failure_kind': 'SandboxUnresponsiveError'}),
    ],
    indirect=['lost'],
)
def test_a_poll_e2b_keeps_losing_keeps_its_error_when_the_cleanup_fails_too(
    monkeypatch, tmp_path, lost, metrics
) -> None:
    """That error decides on the verdict, and on the kind that its metrics name."""
    backend = SandboxBackend(FakeSandbox(False, [_USERS]))
    run = backend.exec_trusted

    def execute(command: str, timeout: int) -> ExecResult:
        if shlex.quote(cli_runtime._POLL) in command:  # every poll, the cleanup's too: one outage
            raise lost()
        return run(command, timeout)

    monkeypatch.setattr(backend, 'exec_trusted', execute)
    with make_trace(tmp_path / 'trace.jsonl', backend) as traced:
        traced.start()
        with pytest.raises(CliExecutionError) as raised:
            traced.run_cli(request(), lambda event: None)
        result = traced.score()
    ended, cleanup = str(raised.value).splitlines()
    assert 'sent again for up to 1 s' in ended and 'may have run already' in ended  # E2B's text
    assert re.fullmatch('CLI transport cleanup failed: Sandbox(Unresponsive)?Error', cleanup)
    trace = load_trace(traced.path)
    assert str(raised.value) in trace.error and trace.error == trace.steps[0].error
    assert str(raised.value) in result.output
    assert result.has_verdict is bool(metrics) and result.metrics == metrics


_ENV = as_session_env(Environment(task='t', verifier_code='return True\n'))
_STEP = Action(action_type='bash', content='touch agent-step-7f3a')


class _Loses(FakeSandbox):
    """A stand-in sandbox whose provider loses each command that holds *marker*, with
    *lose*'s error."""

    def __init__(self, marker: str, lose: Lose) -> None:
        super().__init__(True, [_USERS])
        self._marker, self._lose = marker, lose
        self.sent = 0

    def exec(self, command: str, **options: object) -> ExecResult:
        if self._marker in command:
            self.sent += 1
            raise self._lose()
        return super().exec(command, **options)


def test_an_agent_command_e2b_lost_is_not_sent_again_and_has_no_verdict(lost) -> None:
    box = _Loses('agent-step-7f3a', lost)
    with Session(_ENV, SandboxBackend(box)) as session:
        session.start()
        with pytest.raises(SandboxError, match='may have run already'):
            session.step(_STEP)
        assert session.score().has_verdict is False
    assert box.sent == 1


def test_a_grader_command_e2b_lost_is_not_sent_again_and_has_no_verdict(lost) -> None:
    box = _Loses('DEEPGYM_DEADLINE', lost)
    with Session(_ENV, SandboxBackend(box)) as session:
        session.start()
        session.step(_STEP)
        with pytest.raises(SandboxError, match='may have run already') as raised:
            session.score()
    assert failure_result(raised.value, 'e2b').has_verdict is False
    assert box.sent == 1
