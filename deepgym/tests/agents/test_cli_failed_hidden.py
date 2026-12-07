"""What a Claude Code or Codex run that fails hid (the run's key, and a token glued to it on
stderr, in an event or in the supervisor's error) joins the session trajectory's hidden values,
as a run that ends well does: when its supervisor dies, its supervision fails, the sandbox's
lifetime ends mid-run, or the agent's stop fails after the reply. The reply shows the token
wrapped over two lines, which no detection reads: it stays hidden in every copy after the run,
and so do the key and the token in a grade recorded later with the agent's result's trajectory.
"""

import json
from pathlib import Path

import pytest
from pydantic_core import to_jsonable_python

from deepgym import cli_runtime
from deepgym.agents import Budget, ClaudeCodeAgent, CodexAgent
from deepgym.agents.base import play_episode
from deepgym.console.episode_store import EpisodeStore, record_episode
from deepgym.exceptions import SandboxError, SandboxExpiredError
from deepgym.json_walk import map_json
from deepgym.models import MultiTurnEnvironment
from deepgym.redaction import MARK
from deepgym.session import SandboxBackend, Session
from deepgym.traces import export_traces, load_trace, redact_trace
from tests.agents.test_cli_found_when_hidden import GITHUB, KEY
from tests.agents.test_cli_reply import _ReplyGrader, keyed, packet
from tests.agents.test_cli_reply_stored import _replying, _shown_by_a_tool
from tests.test_cli_runtime import request
from tests.test_sandboxes import _USERS, FakeSandbox
from tests.test_traces_agents import make_trace

GLUED = f'{KEY}{GITHUB}'
WRAPPED = f'{GITHUB[:24]}\n{GITHUB[24:]}'
FAILURES = {  # each: how the run fails, and where the glued token shows
    'supervisor dies, token on stderr': ('died', 'stderr'),
    'supervisor dies, token in an event': ('died', 'event'),
    'supervision fails, token in its error': ('error', 'error'),
    'sandbox lifetime ends, token on stderr': ('expired', 'stderr'),
    'stop fails after the reply, token on stderr': ('cleanup', 'stderr'),
}


MALFORMED = {  # a status the supervisor never writes, as a tampered or broken one reads
    'a list': ['exit_code', 0],
    'a string': 'exit_code=0',
    'a number': 7,
    # Stops the host did not ask for and the supervisor never makes itself.
    'an unasked setup_error stop': {'exit_code': -9, 'stop_reason': 'setup_error'},
    'an unasked model_mismatch stop': {'exit_code': -9, 'stop_reason': 'model_mismatch'},
    'an unasked refusal stop': {'exit_code': -9, 'stop_reason': 'refusal'},
    'an unasked stop that is a list': {'exit_code': -9, 'stop_reason': ['time_budget']},
    'a dict whose error is a dict': {'exit_code': 1, 'stop_reason': None, 'error': {'at': GLUED}},
    'a dict whose error is a list': {'exit_code': 1, 'stop_reason': None, 'error': [GLUED]},
    'a dict whose exit code is text': {'exit_code': '0', 'stop_reason': None},
    'a dict whose exit code is a fraction': {'exit_code': 1.5, 'stop_reason': None},
    'a dict whose exit code is true': {'exit_code': True, 'stop_reason': None},
    'a dict whose exit code is false': {'exit_code': False, 'stop_reason': None},
    'a dict with no stop reason': {'exit_code': 0},
    'a dict with no exit code': {'stop_reason': None},
    'a dict whose version is a number': {'exit_code': 0, 'stop_reason': None, 'cli_version': 1.2},
    'a dict whose version error is a number': {
        'exit_code': 0,
        'stop_reason': None,
        'version_error': 3,
    },
}


def _then(lines: list, ending: object) -> object:
    """A poll that reads *lines* while the CLI runs, then *ending*: a status to return, or an
    error to raise."""
    polls = iter([packet(lines, None)])

    def poll(*args: object) -> dict:
        for read in polls:
            return read
        if isinstance(ending, BaseException):
            raise ending
        return packet([], ending)

    return poll


def _expires(lines: list) -> object:
    """A poll that reads *lines* while the CLI runs, then finds the sandbox's lifetime over."""
    return _then(lines, SandboxExpiredError('The sandbox reached the end of its lifetime'))


def _fails(monkeypatch: pytest.MonkeyPatch, how: str, where: str, agent_type: type) -> None:
    """Make the CLI show the glued token (*where*), reply with it wrapped, and fail *how*."""
    shown = {
        'stderr': [f'curl: (22) auth failed with {GLUED}'],
        'event': [_shown_by_a_tool(f'auth {GLUED}\n', agent_type)],
        'error': [],
    }[where]
    lines = [*shown, *_replying(f'The token is {WRAPPED} there.', agent_type)]
    ended = {'exit_code': 0, 'stop_reason': None}
    if how == 'error':
        ended['error'] = f'worker failed with {GLUED}'
    poll = {
        'died': lambda *args: packet(lines, None, alive=False),
        'expired': _expires(lines),
    }.get(how, lambda *args: packet(lines, ended))
    monkeypatch.setattr(cli_runtime, '_poll', poll)
    monkeypatch.setattr(cli_runtime.time, 'sleep', lambda seconds: None)
    if how == 'cleanup':
        stop, stops = SandboxBackend.stop_agent, iter([True])

        def failing_once(self: SandboxBackend) -> None:
            if next(stops, False):
                raise SandboxError('stop failed')
            stop(self)

        monkeypatch.setattr(SandboxBackend, 'stop_agent', failing_once)


def _after_the_step(value: object) -> str:
    """*value* as JSON without its steps: a step's CLI events are kept as the run stored them,
    in every copy, so they show the token wrapped as the reply did (see hide_found)."""

    def without(part: object) -> object:
        if isinstance(part, dict):
            return {k: without(v) for k, v in part.items() if k not in {'step', 'steps', 'frames'}}
        return [without(v) for v in part] if isinstance(part, list) else part

    return json.dumps(without(value))


def _texts(event: dict) -> list[str]:
    """Every key and string of *event*."""
    found: list[str] = []
    map_json(
        event, lambda text, _: found.append(text) or text, lambda key, _: found.append(key) or key
    )
    return found


def _lines(path: Path) -> list[object]:
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.mark.parametrize('agent_type', [ClaudeCodeAgent, CodexAgent])
@pytest.mark.parametrize('failure', FAILURES)
def test_what_a_failed_run_hid_stays_hidden_in_every_copy_after_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failure: str, agent_type: type
) -> None:
    _fails(monkeypatch, *FAILURES[failure], agent_type)
    with make_trace(tmp_path / 't.jsonl', _ReplyGrader(), final_verifier_code='print(1)') as traced:
        result, grade = play_episode(traced, keyed(agent_type), task='Find it', budget=Budget())
        live = traced.trace

    store, db = EpisodeStore(tmp_path / 'c.db'), tmp_path / 'c.db'
    later = grade.model_copy(update={'stderr': f'key {KEY}, file: {WRAPPED}'})
    export_traces([live], 'jsonl', tmp_path / 'out.jsonl')
    copies = {
        'trace file': _lines(tmp_path / 't.jsonl'),
        'tr.trace': live.model_dump(mode='json'),
        'record_episode(tr.trace)': store.get(record_episode(live, db_path=db)).model_dump(),
        'export_traces([tr.trace])': _lines(tmp_path / 'out.jsonl'),
        'export': redact_trace(load_trace(tmp_path / 't.jsonl')).model_dump(mode='json'),
        'a later grade': store.get(record_episode(result.trajectory, later, db_path=db)).result,
    }
    shown = {name: _after_the_step(to_jsonable_python(held)) for name, held in copies.items()}

    assert [name for name, text in shown.items() if GITHUB[24:] in text or KEY in text] == []
    assert grade.error_type is not None and KEY in result.trajectory.hidden


def _played(monkeypatch: pytest.MonkeyPatch) -> Session:
    """A session whose Claude Code run died after it showed the glued token on stderr."""
    _fails(monkeypatch, 'died', 'stderr', ClaudeCodeAgent)
    session = Session(
        MultiTurnEnvironment(task='Find it', cli_provider_egress=True), _ReplyGrader()
    )
    play_episode(session, keyed(ClaudeCodeAgent), task='Find it', budget=Budget())
    return session


def test_a_failed_run_whose_redaction_fails_still_hands_over_its_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failing(*args: object) -> None:
        raise ValueError('redaction failed')

    monkeypatch.setattr(cli_runtime, 'redact_run', failing)

    assert KEY in _played(monkeypatch).trajectory.hidden


def test_a_run_outside_a_session_hands_nothing_to_an_earlier_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _played(monkeypatch)
    before = set(session.trajectory.hidden)

    backend = SandboxBackend(FakeSandbox(False, [_USERS]))
    with pytest.raises(SandboxError):  # the same CLI, dying again
        backend.run_cli(request(env={'ANTHROPIC_API_KEY': 'fixture-other-4567'}), lambda _: None)

    assert session.trajectory.hidden == before


@pytest.mark.parametrize('agent_type', [ClaudeCodeAgent, CodexAgent])
@pytest.mark.parametrize('status', MALFORMED)
def test_a_malformed_status_fails_closed_and_is_scored(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, status: str, agent_type: type
) -> None:
    # The token glued to the run's key in an event: only the run's full redaction hides it.
    lines = [_shown_by_a_tool(f'auth {GLUED}\n', agent_type), *_replying('Done.', agent_type)]
    monkeypatch.setattr(cli_runtime, '_poll', _then(lines, MALFORMED[status]))
    monkeypatch.setattr(cli_runtime.time, 'sleep', lambda seconds: None)
    with make_trace(tmp_path / 't.jsonl', _ReplyGrader(), final_verifier_code='print(1)') as traced:
        result, grade = play_episode(traced, keyed(agent_type), task='Find it', budget=Budget())

    stored = (tmp_path / 't.jsonl').read_text() + result.model_dump_json()
    assert GITHUB[4:] not in stored and KEY not in stored and KEY in result.trajectory.hidden
    # A supervision failure none of _SETUP_FAILURES names: scored, as execute_cli's rule says.
    assert grade.has_verdict and grade.error_type == 'policy_sandbox_failure'
    assert grade.output == 'CLI supervision failed: its status is malformed'


def test_an_interrupt_in_a_failed_runs_redaction_hides_every_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def interrupted(*args: object) -> None:
        raise KeyboardInterrupt

    _fails(monkeypatch, 'died', 'event', CodexAgent)
    monkeypatch.setattr(cli_runtime, 'redact_run', interrupted)
    handed: list[dict] = []  # the events a session stores when a run fails

    with pytest.raises(KeyboardInterrupt):
        SandboxBackend(FakeSandbox(False, [_USERS])).run_cli(request(), handed.append)

    assert handed and {text for event in handed for text in _texts(event)} == {MARK}
