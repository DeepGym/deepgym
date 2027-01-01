"""A server can lose the conversation, or cut it to fit its context, without a word. A request with
fewer input tokens than an earlier one is a sign of it, so DeepGym warns, once for each model, and
scores the run as before. The real SDK over mock transports."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from deepgym.agents.kept_responses import InputCount
from tests.agents.test_api import GET_BUG, _install, function_call, message, response
from tests.agents.test_computer import CLICK
from tests.agents.test_provider_faults import _run
from tests.http_app import App
from tests.test_screen_says_why import in_a_temporary_folder, screen  # noqa: F401

FEWER = 'counted fewer input tokens for a request than for an earlier one of the same run'
REPLIES = {  # one that acts, and the last one
    'openai': (CLICK, message('Done.')),
    'openai tool': (function_call('tracker', GET_BUG), function_call('done', {})),
}
AGENTS = pytest.mark.parametrize('kind', REPLIES)
WROTE = 500  # tokens in each reply, most of them a thought
WARNED = {
    'forgotten': (189, 177, 177),
    'forgotten, but first an output longer than the task': (189, 230, 177),
    'kept, and only new tokens counted': (189, 12, 12),
    'cut to fit a context of 4,096 tokens': (189, 4000, 3100),
    'cut later on': (189, 700, 3000, 4000, 2400),
}
NOT_WARNED = {
    'kept': (189, 700, 1210),
    'kept, but not what the model had thought': (189, 700, 1210, 260),
    'kept, with a small screenshot at last': (1400, 2600, 2660),
    'the same count': (189, 189),
    'none counted at one turn': (189, 0, 700),
    'none counted at first': (0, 177, 150),
    'one request': (189,),
}


@pytest.fixture(autouse=True)
def nothing_said_yet(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr('deepgym.error_text._warned', {})


def _count(monkeypatch: pytest.MonkeyPatch, kind: str, *counts: int, runs: int = 1) -> None:
    """A server that counts so many input tokens for the requests of each of so many runs, those of
    a later request from its cache but for ten."""
    turns = [(turn, count) for turn, count in enumerate(counts, 1)] * runs

    def respond(httpx, index):
        turn, count = turns[index]
        body = response(REPLIES[kind][turn == len(counts)])
        cached = max(count - 10, 0) if turn > 1 else 0
        body['usage'] |= {
            'input_tokens': count,
            'output_tokens': WROTE,
            'input_tokens_details': {'cached_tokens': cached},
        }
        return httpx.Response(200, json=body)

    _install(monkeypatch, 'openai', respond)


def _warned(caplog: pytest.LogCaptureFixture) -> list[str]:
    """The models that a warning named."""
    said = [record for record in caplog.records if FEWER in record.getMessage()]
    assert all(record.levelno == logging.WARNING for record in said)
    return [record.getMessage().split(FEWER)[0] for record in said]


@AGENTS
@pytest.mark.parametrize('case', [*WARNED, *NOT_WARNED])
def test_a_count_that_is_too_low_is_told_and_the_run_goes_on(
    case: str,
    kind: str,
    app: App,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    counts = {**WARNED, **NOT_WARNED}[case]
    _count(monkeypatch, kind, *counts)

    result, judged = _run(kind, app)

    assert (result.termination_reason, result.error, judged) == ('completed', None, True)
    assert result.usage.input_tokens + result.usage.cache_read_tokens == sum(counts)
    assert _warned(caplog) == ['The server of test '] * (case in WARNED)


def test_it_is_told_once_for_each_model(caplog: pytest.LogCaptureFixture) -> None:
    for model in ('gpt-test', 'gpt-test', 'gpt-other'):
        counted = InputCount(model)
        for count in (189, 177, 150):
            counted.compare({'usage': {'input_tokens': count, 'output_tokens': WROTE}})

    assert _warned(caplog) == ['The server of gpt-test ', 'The server of gpt-other ']


@pytest.mark.parametrize('counts', [(189, 177), (189, 223)], ids=['fewer', 'more'])
def test_a_screen_keeps_its_scores_and_its_report(
    counts: tuple[int, ...],
    app: App,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    verdict = json.dumps({'score': 1.0, 'passed': True})
    made = f'app_env({app.url!r}, final_verifier_code={f"print({verdict!r})"!r})'
    Path('gym.py').write_text(f'from tests.http_app import app_env\n\nENV = {made}\n')
    _count(monkeypatch, 'openai tool', *counts, runs=3)

    assert screen('gym.py:ENV', '--agent', 'openai-tool', '--attempts', '3') == 0

    _, row, _ = map(json.loads, Path('screen.jsonl').read_text(encoding='utf-8').splitlines())
    assert [(a['score'], a['reason'], a['details']) for a in row['attempts']] == [
        (1.0, None, None)
    ] * 3
    assert _warned(caplog) == ['The server of some-model '] * (counts[1] < counts[0])
