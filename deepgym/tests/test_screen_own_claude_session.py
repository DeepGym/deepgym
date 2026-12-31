"""``deepgym screen --agent claude-code`` on a gym that is a session, with the login alone: the
host's Claude Code works there from outside, with the tools of the gym. A program of ours does what
the real one does (see claude_sessions.py). These gyms have API tools: in local mode a session has
no sandbox for a model's commands."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from deepgym.judge import SHORT_TEMP
from tests.claude_answers import AT_LIMIT, MODEL, TOKEN, failed, given, limited
from tests.claude_sessions import DONE, call, turn, works
from tests.http_app import App
from tests.test_ctrl_c import _DEEPGYM, _after_ctrl_c, _running, _runs, _until
from tests.test_screen_cli_spend import RATES
from tests.test_screen_own_claude import LOCAL, screen, the_trace
from tests.test_screen_own_claude import host as own_host  # noqa: F401

LOOKS = turn(call('tracker', {'method': 'GET', 'path': '/rest/bug/1'}))


@pytest.fixture
def host(own_host: Path, app: App) -> Path:  # noqa: F811
    """That host, with two gyms in its folder whose solver works on an app."""
    _gyms(Path('gyms.py'), app.url)
    return own_host


def _gyms(file: Path, url: str) -> None:
    verdict = json.dumps({'score': 1.0, 'passed': True})
    file.write_text(f"""
from tests.http_app import app_env

ONE = app_env({url!r}, final_verifier_code={f'print({verdict!r})'!r})
TWO = ONE.model_copy(update={{'task': 'Triage bug 2.'}})
""")


def test_the_login_alone_is_enough_for_a_session(
    host: Path, app: App, capsys: pytest.CaptureFixture[str]
) -> None:
    works(host, *LOOKS, *DONE)

    code, (row,), _ = screen('gyms.py:ONE', '--attempts', '1')

    assert (code, capsys.readouterr().err) == (0, '')
    assert (row['band'], row['valid'], row['solved']) == ('solved', 1, 1)
    (attempt,) = row['attempts']
    assert (attempt['served_models'], attempt['effort']) == ([MODEL] * 2, 'max')  # 2 replies
    assert attempt['cost_usd'] is None and 'login' in attempt['unknown_cost_reason']
    assert [request['line'] for request in app.requests] == ['GET /rest/bug/1 HTTP/1.1']


@pytest.mark.parametrize(('option', 'effort'), [((), 'max'), (('--effort', 'high'), 'high')])
def test_the_trace_of_a_session_says_that_claude_code_worked_from_outside(
    option: tuple[str, ...], effort: str, host: Path
) -> None:
    """Under a name of its own: another harness is the Claude Code inside a sandbox."""
    works(host, *LOOKS, *DONE)

    screen('gyms.py:ONE', '--attempts', '1', *option)

    (run,), trace = given(host), the_trace()
    assert run['argv'][run['argv'].index('--effort') + 1] == effort
    system = run['argv'][run['argv'].index('--system-prompt') + 1]
    assert 'HTTP' in system and system.endswith('What you say then is your final answer.')
    agent = trace.provenance.agent
    assert (agent.name, agent.version, agent.model) == ('claude-code-outside', '2.1.358', 'haiku')
    assert agent.served_models == (MODEL,)
    assert agent.sampling['effort'] == effort and agent.sampling['attempt'] == 1
    assert agent.sampling['system_prompt'].startswith('the first message. Claude Code adds ')
    assert 'upper limit' in agent.sampling['max_tokens'] and 'login' in agent.sampling['cost']
    (step,) = trace.steps
    assert step.action.action_type == 'tool' and '"status": 200' in step.observation.content
    kept = [path.read_text() for path in (Path('screen.jsonl'), *Path('traces').iterdir())]
    assert TOKEN not in ''.join(kept)


def test_with_a_key_a_session_has_a_cost(host: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('CLAUDE_CODE_OAUTH_TOKEN')
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'sk-ant-api03-k')
    Path('prices.json').write_text(json.dumps({MODEL: RATES}))
    works(host, *LOOKS, *DONE)

    _, (row,), _ = screen('gyms.py:ONE', '--attempts', '1', '--prices', 'prices.json', model=MODEL)

    (attempt,) = row['attempts']
    assert attempt['cost_usd'] == pytest.approx(2 * (11 * 3 + 77 * 15) / 1_000_000)


@pytest.mark.parametrize(
    ('model', 'identity'), [('claude-opus-5-6', 'mismatch'), (MODEL, 'matched')]
)
def test_a_session_of_another_model_than_the_one_named_has_no_verdict(
    model: str, identity: str, host: Path
) -> None:
    works(host, *LOOKS, *DONE)

    _, (row,), _ = screen('gyms.py:ONE', '--attempts', '1', model=model)

    (attempt,) = row['attempts']
    assert attempt['model_identity'] == identity
    assert attempt['reason'] == ('model_mismatch' if identity == 'mismatch' else None)
    assert attempt['score'] == (None if identity == 'mismatch' else 1.0)


def test_a_session_that_a_request_ended_says_so(
    host: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    works(host, *LOOKS, *failed('Prompt is too long', 'invalid_request', 400))

    code, (row,), _ = screen('gyms.py:ONE', '--attempts', '1')

    (attempt,) = row['attempts']
    why = 'Claude Code: Prompt is too long'
    assert (code, attempt['score'], attempt['reason'], attempt['details']) == (0, 0.0, 'error', why)
    said = f'Ended early and counted as not solved in 1 of 1 attempts: {why}\n'
    assert capsys.readouterr().err == said


def test_a_login_that_reaches_its_limit_in_a_session_ends_the_screen(host: Path) -> None:
    """What the model did up to then stays on record, without a verdict."""
    works(host, *LOOKS, limited(resetsAt=1798731540), *failed(AT_LIMIT, 'rate_limit', 429))

    code, rows, _ = screen('gyms.py:ONE', 'gyms.py:TWO', '--concurrency', '1')

    first, second = rows
    assert code == 2 and len(given(host)) == 1
    assert (first['band'], first['no_verdict_reasons']) == ('unmeasured', {'login_limit': 1})
    assert {entry['reason'] for entry in second['not_run']} == {'not run (login limit)'}
    trace = the_trace()
    assert (len(trace.steps), trace.result) == (1, None)
    assert 'The login of your Claude Code has reached its limit' in trace.error


def test_ctrl_c_ends_the_claude_code_that_works_in_a_session(tmp_path: Path) -> None:
    """With the program that it started for DeepGym's tools, and their socket."""
    (bin_folder := tmp_path / 'bin').mkdir()
    _gyms(tmp_path / 'gyms.py', 'http://127.0.0.1:1')
    works(bin_folder)
    code = f"""
import os, sys
from deepgym.factory import host_cli
sys.path.append({os.getcwd()!r})
os.environ['PATH'] = {str(bin_folder)!r} + os.pathsep + os.environ['PATH']
os.environ['CLAUDE_CODE_OAUTH_TOKEN'] = {TOKEN!r}
host_cli.check_cli = lambda *_: ''
host_cli.check_claude = lambda _: None
"""
    args = ['gyms.py:ONE', '--agent', 'claude-code', '--model', 'haiku', '--attempts', '2', *LOCAL]

    def servers() -> list[int]:
        return [int(path.read_text() or 0) for path in bin_folder.glob('server-*')]

    with _running(tmp_path, code + _DEEPGYM, 'screen', *args) as process:
        _until(lambda: len(servers()) == 2 and all(servers()))
        sockets = [_socket(run['argv']) for run in given(bin_folder)]
        assert all(path.exists() for path in sockets)
        said = _after_ctrl_c(process)

    assert process.returncode == 130 and said.endswith('\nInterrupted.\n')
    _until(lambda: not any(map(_runs, [run['pid'] for run in given(bin_folder)] + servers())))
    assert not any(path.parent.exists() for path in sockets)


def _socket(arguments: list[str]) -> Path:
    """Where the program that Claude Code starts reaches DeepGym, as its *arguments* say."""
    servers = json.loads(arguments[arguments.index('--mcp-config') + 1])['mcpServers']
    path = Path(servers['deepgym']['args'][-1])
    assert path.is_relative_to(SHORT_TEMP)
    return path
