"""``deepgym screen`` with a model of Anthropic's that has no effort levels, such as Claude Haiku
4.5: it is asked without one, for as much output and thinking as it takes. With ``--effort`` the
screen ends before the first attempt."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from deepgym import DeepGym, cli_runtime, load_environment, screen_runner
from deepgym.screen_effort import anthropic_limits
from deepgym.traces import load_trace, traces_dir
from tests.agents.test_cli_relay_agent import CLAUDE, _finished
from tests.anthropic_solver import (
    ADAPTIVE,
    BETWEEN_CALLS,
    HAIKU,
    OPUS,
    OPUS_4_5,
    UP_TO_63_999,
    Ask,
    stand_in,
)
from tests.http_app import PASSES, App, app_env
from tests.test_factory import _cli
from tests.test_screen_host_login import ENV, _sampling
from tests.test_screen_host_login import host as relayed_host  # noqa: F401


def _screen(*options: str) -> int:
    asks_for = ('--agent', 'anthropic-completion', '--model', 'test', '--attempts', '2', *options)
    return _cli('screen', 'fizzbuzz', *asks_for, '--mode', 'local', '--allow-local-exec')


def _sampled(trace_id: str | None) -> dict:
    """What a trace says of how the model was asked, but for the attempt's number."""
    sampling = load_trace(traces_dir() / f'{trace_id}.jsonl').provenance.agent.sampling
    return {name: value for name, value in sampling.items() if name != 'attempt'}


def test_the_model_is_asked_without_a_level(
    bare_host: Path,
    keys: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    asked = stand_in(monkeypatch, HAIKU)
    monkeypatch.chdir(bare_host)

    code = _screen()

    _, row, _ = map(json.loads, Path('screen.jsonl').read_text(encoding='utf-8').splitlines())
    assert (code, row['band'], row['valid']) == (0, 'solved', 2)
    assert asked == [None, *[Ask(64_000, None, UP_TO_63_999)] * 2]
    for attempt in row['attempts']:
        assert attempt['effort'] is None
        assert _sampled(attempt['trace_id']) == {'effort': None, 'max_tokens': 64_000}
    assert 'Difficulty, going by test: easy.' in capsys.readouterr().out


def test_a_named_level_ends_the_screen_before_its_first_attempt(
    bare_host: Path,
    keys: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    asked = stand_in(monkeypatch, HAIKU)
    monkeypatch.chdir(bare_host)

    code = _screen('--effort', 'high')

    said = capsys.readouterr().err.splitlines()[-1]
    assert (code, said) == (2, 'Error: test has no effort levels. Leave --effort out')
    assert (asked, Path('screen.jsonl').exists()) == ([None], False)


@pytest.mark.parametrize(
    ('model', 'most'),
    [
        (HAIKU, Ask(64_000, None, UP_TO_63_999)),
        (OPUS_4_5, Ask(64_000, 'high', UP_TO_63_999)),
        (OPUS, Ask(128_000, 'max', ADAPTIVE)),
    ],
    ids=['haiku-4-5', 'opus-4-5', 'opus-5-6'],
)
@pytest.mark.parametrize('agent', ['anthropic-completion', 'anthropic-tool'])
def test_an_attempt_asks_for_the_most_that_the_model_takes(
    agent: str,
    model: dict,
    most: Ask,
    keys: None,
    app: App,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked = stand_in(monkeypatch, model)
    env = load_environment('fizzbuzz')
    if agent == 'anthropic-tool':
        env = app_env(app.url, final_verifier_code=PASSES)
        most = most._replace(beta=BETWEEN_CALLS if most.thinking == UP_TO_63_999 else None)

    attempt = screen_runner.make_runner(DeepGym(mode='local'), agent)(env, 'test', 1)

    assert asked == [None, most]
    assert (attempt.score, attempt.effort) == (1, most.effort)
    sampling = {'effort': most.effort, 'max_tokens': most.max_tokens}
    assert _sampled(attempt.trace_id) == sampling


def test_claude_code_in_a_sandbox_gets_no_level_for_it(
    relayed_host: SimpleNamespace,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With a key. A login leaves the level unnamed too, but says why its cost is unknown."""
    monkeypatch.delenv('CLAUDE_CODE_OAUTH_TOKEN')
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'k-123')
    found = ('claude-haiku-4-5-20251001', [], 64_000, 63_999)
    monkeypatch.setattr(screen_runner, 'anthropic_limits', lambda *_, **__: found)
    monkeypatch.setattr(cli_runtime, '_poll', _finished(CLAUDE))
    runner = screen_runner.make_runner(relayed_host.dg, 'claude-code', host_relay=True)

    attempt = runner(ENV, 'claude-haiku-4-5', 1)

    files = relayed_host.sandbox.files.items()
    (config,) = [json.loads(data) for path, data in files if path.endswith('/request.json')]
    assert '--effort' not in config['argv']
    assert config['env']['CLAUDE_CODE_MAX_OUTPUT_TOKENS'] == '64000'
    assert (attempt.effort, attempt.unknown_cost_reason) == (None, None)
    assert _sampling(relayed_host, attempt.trace_id)['effort'] is None


@pytest.mark.parametrize(
    'left_out',
    [
        {'capabilities': None},
        {'capabilities': {'effort': None}},
        {'capabilities': {'effort': {}}},
        {'capabilities': {'effort': {'supported': True}}},
        {'max_tokens': None},
    ],
    ids=['everything', 'the-effort', 'all-on-the-effort', 'the-levels', 'the-output'],
)
def test_a_model_that_little_is_said_of_does_not_count_as_one_without_levels(
    left_out: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    stand_in(monkeypatch, {**HAIKU, **left_out})

    with pytest.raises(ValueError, match='did not declare a maximum output and effort level'):
        anthropic_limits('test')
