"""``deepgym screen --agent claude-code`` on a gym that takes one answer, with the login alone: what
it reports and records, and what it does once the login has reached its limit. A program of ours
answers as the host's Claude Code does (test_claude_code_reply_cli.py tries the real one)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from deepgym.factory.builder_credentials import HostCredential
from deepgym.screen import ScreenAttempt
from deepgym.screen_batch import Spend
from deepgym.traces import Trace, load_trace
from tests.claude_answers import (
    AT_LIMIT,
    LOGIN_AT_LIMIT,
    MODEL,
    TOKEN,
    Event,
    answer,
    failed,
    given,
    own_claude,
    started,
)
from tests.conftest import ENVS_DIR
from tests.test_ctrl_c import _DEEPGYM, _after_ctrl_c, _running, _runs, _until
from tests.test_factory import _cli

SOLVES = (ENVS_DIR / 'fizzbuzz/reference_solution.py').read_text(encoding='utf-8')
LOCAL = ('--mode', 'local', '--allow-local-exec', '--skip-start-state')


@pytest.fixture
def host(bare_host: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A host with a login of Claude Code and nothing else: no API key, and no SDK."""
    (bin_folder := bare_host / 'bin').mkdir()
    monkeypatch.chdir(bare_host)
    monkeypatch.setenv('PATH', f'{bin_folder}{os.pathsep}{os.environ["PATH"]}')
    monkeypatch.setenv('CLAUDE_CODE_OAUTH_TOKEN', TOKEN)
    monkeypatch.setenv('DEEPGYM_TRACES_DIR', str(bare_host / 'traces'))
    for name in ('anthropic', 'openai'):
        monkeypatch.setitem(sys.modules, name, None)
    return bin_folder


def screen(*arguments: str, model: str = 'haiku') -> tuple[int, list[dict], dict]:
    """The exit code of a screen with the host's Claude Code, its rows and its summary."""
    code = _cli('screen', *arguments, '--agent', 'claude-code', '--model', model, *LOCAL)
    lines = Path('screen.jsonl').read_text(encoding='utf-8').splitlines()
    _, *rows, summary = map(json.loads, lines)
    return code, rows, summary


def the_trace() -> Trace:
    (path,) = Path('traces').glob('*.jsonl')
    return load_trace(path)


def test_the_login_alone_is_enough(host: Path, capsys: pytest.CaptureFixture[str]) -> None:
    own_claude(host, [*started(), *answer(SOLVES)])

    code, (row,), _ = screen('fizzbuzz', '--attempts', '2')

    assert (code, capsys.readouterr().err) == (0, '')
    assert (row['band'], row['valid'], row['solved']) == ('solved', 2, 2)
    for attempt in row['attempts']:
        assert (attempt['served_models'], attempt['effort']) == ([MODEL], 'max')
        assert attempt['cost_usd'] is None and 'login' in attempt['unknown_cost_reason']
    assert len(given(host)) == 2  # one Claude Code for each attempt


def test_the_trace_says_that_claude_code_asked_and_how(host: Path) -> None:
    own_claude(host, [*started(), *answer(SOLVES)])

    screen('fizzbuzz', '--attempts', '1')

    trace = the_trace()
    agent = trace.provenance.agent
    assert (agent.name, agent.version, agent.model) == ('claude-code', '2.1.358', 'haiku')
    assert agent.served_models == (MODEL,)
    assert agent.sampling['effort'] == 'max' and agent.sampling['attempt'] == 1
    assert agent.sampling['system_prompt'].startswith('none of ours. Claude Code adds ')
    assert 'upper limit' in agent.sampling['max_tokens'] and 'login' in agent.sampling['cost']
    (run,), (step,) = given(host), trace.steps
    asked, replied = step.messages
    assert asked.content == run['prompt']
    assert json.loads(replied.content)['content'][1] == {'type': 'text', 'text': SOLVES}
    kept = [path.read_text() for path in (Path('screen.jsonl'), *Path('traces').iterdir())]
    assert TOKEN not in ''.join(kept)


@pytest.mark.parametrize(
    ('model', 'identity'),
    [
        (MODEL, 'matched'),
        ('claude-opus-5-6', 'mismatch'),
        ('haiku', 'unverified_alias'),
        (f'{MODEL}[1m]', 'unverified_alias'),  # Claude Code's word for a longer context window
    ],
)
def test_another_model_than_the_one_named_has_no_verdict(
    model: str, identity: str, host: Path
) -> None:
    """As with the API. What an alias stands for, only Claude Code knows."""
    own_claude(host, [*started(), *answer(SOLVES)])

    _, (row,), _ = screen('fizzbuzz', '--attempts', '1', model=model)

    (attempt,) = row['attempts']
    assert (attempt['served_models'], attempt['model_identity']) == ([MODEL], identity)
    assert attempt['reason'] == ('model_mismatch' if identity == 'mismatch' else None)
    assert attempt['score'] == (None if identity == 'mismatch' else 1.0)


def test_each_attempt_takes_the_login_of_its_time(
    host: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A long screen outlasts a login, and the host's Claude Code renews it in the meantime."""
    own_claude(host, [*started(), *answer(SOLVES)])
    renewed = [TOKEN, TOKEN.swapcase()]
    logins = (HostCredential({'CLAUDE_CODE_OAUTH_TOKEN': t}, {}, frozenset(), '') for t in renewed)
    monkeypatch.setattr('deepgym.screen_own_claude.host_credential', lambda _: next(logins))

    screen('fizzbuzz', '--attempts', '2', '--concurrency', '1')

    assert {run['env']['CLAUDE_CODE_OAUTH_TOKEN'] for run in given(host)} == {*renewed}


def test_a_login_at_its_limit_ends_the_screen(
    host: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Each further attempt would end the same way. None of them is a zero."""
    own_claude(host, LOGIN_AT_LIMIT)

    gyms = ('fizzbuzz', 'reverse_string')
    code, rows, summary = screen(*gyms, '--attempts', '3', '--concurrency', '1')

    assert code == 2 and len(given(host)) == 1  # nothing was measured, and one asked
    first, second = rows
    assert (first['band'], first['no_verdict_reasons']) == ('unmeasured', {'login_limit': 1})
    assert first['attempts'][0]['effort'] == 'max'
    left = [(entry['number'], entry['reason']) for entry in first['not_run'] + second['not_run']]
    assert left == [(number, 'not run (login limit)') for number in (2, 3, 1, 2, 3)]
    assert (summary['attempts'], summary['not_run'], second['attempts']) == (1, 5, [])
    out, err = capsys.readouterr()
    assert out.splitlines()[0].endswith('\t2 not run (login limit)') and 'spend limit' not in out
    assert err == (
        'No verdict in 1 of 1 attempts: The login of your Claude Code has reached its limit, so '
        f'no other attempt starts. It says: {AT_LIMIT}\n'
    )


def test_a_gate_is_undecided_where_the_limit_is_reached(host: Path) -> None:
    own_claude(host, LOGIN_AT_LIMIT)

    _, rows, _ = screen('fizzbuzz', 'reverse_string', '--gate', '--concurrency', '1')

    assert [row['gate']['decision'] for row in rows] == ['unresolved'] * 2
    assert len(given(host)) == 1 and rows[1]['not_run'][0]['reason'] == 'not run (login limit)'


AT_ITS_LIMIT = ScreenAttempt(trace_id='t', score=None, passed=None, reason='login_limit')


def test_a_spend_limit_is_named_before_the_logins() -> None:
    """An attempt of unknown cost has reached it too, and the line on the spend counts them all."""
    for limit, reason in (None, 'not run (login limit)'), (5.0, None):
        spend = Spend(limit)
        spend.run(lambda *_: AT_ITS_LIMIT, None, 'haiku', 1)
        assert spend.run(lambda *_: AT_ITS_LIMIT, None, 'haiku', 2) == reason
        assert spend.summary()['not_run'] == 1


def test_an_answer_that_was_on_its_way_does_not_open_the_login_again() -> None:
    spend = Spend(None)

    def answers(*_: object) -> ScreenAttempt:
        spend.run(lambda *_: AT_ITS_LIMIT, None, 'haiku', 2)  # ends while this one still runs
        return ScreenAttempt(trace_id='t', score=1.0, passed=True)

    spend.run(answers, None, 'haiku', 1)

    assert spend.run(answers, None, 'haiku', 3) == 'not run (login limit)'


@pytest.mark.parametrize(
    ('events', 'reason'),
    [
        (failed('API Error: 401 Invalid bearer token', 'authentication_failed', 401), None),
        (failed('API Error: Connection dropped', 'server_error'), None),
        (answer(SOLVES, None), None),
        (answer(SOLVES[:40], 'max_tokens'), 'output_limit'),
        (answer('I will not.', 'refusal'), 'refusal'),
    ],
    ids=['login-refused', 'connection-lost', 'broke-off', 'cut-off', 'refused'],
)
def test_only_what_the_model_did_is_a_zero(
    events: list[Event], reason: str | None, host: Path
) -> None:
    own_claude(host, [*started(), *events])

    code, (row,), _ = screen('fizzbuzz', '--attempts', '2', '--concurrency', '1')

    assert len(given(host)) == 2  # the next attempt may well get its answer
    if reason:
        assert (code, row['valid'], row['policy_failures']) == (0, 2, {reason: 2})
        for attempt in row['attempts']:
            assert attempt['score'] == 0.0 and attempt['details'].startswith('Reply stopped: ')
    else:
        assert (code, row['valid']) == (2, 0)
        assert row['no_verdict_reasons'] == {'provider_error': 2}


def test_ctrl_c_ends_the_claude_code_that_is_thinking(tmp_path: Path) -> None:
    (bin_folder := tmp_path / 'bin').mkdir()
    own_claude(bin_folder, started())
    code = f"""
import os
from deepgym.factory import host_cli
os.environ['PATH'] = {str(bin_folder)!r} + os.pathsep + os.environ['PATH']
os.environ['CLAUDE_CODE_OAUTH_TOKEN'] = {TOKEN!r}
host_cli.check_cli = lambda *_: ''
host_cli.check_claude = lambda _: None
"""
    args = ['fizzbuzz', '--agent', 'claude-code', '--model', 'haiku', '--attempts', '2', *LOCAL]
    with _running(tmp_path, code + _DEEPGYM, 'screen', *args) as process:
        _until(lambda: len(given(bin_folder)) == 2)
        said = _after_ctrl_c(process)

    assert process.returncode == 130 and said.endswith('\nInterrupted.\n')
    _until(lambda: not any(_runs(run['pid']) for run in given(bin_folder)))
