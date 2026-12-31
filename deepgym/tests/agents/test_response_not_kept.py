"""An OpenAI agent names the response that a request goes on from. A server that did not keep it
refuses the request: no verdict, as the policy has no part in that. Any other refusal after the
first turn stays the policy's.

The real SDK over mock transports, with what the servers answered.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from deepgym.agents.kept_responses import RESPONSE_NOT_KEPT
from deepgym.traces import load_trace, traces_dir
from tests.agents.test_api import _install
from tests.agents.test_first_call import FIRST
from tests.agents.test_provider_faults import _run
from tests.console_jobs_support import serve_env, start_job
from tests.http_app import App, app_env
from tests.test_console_jobs import _stored_episodes
from tests.test_screen_says_why import in_a_temporary_folder, screen  # noqa: F401

_KIND = {'type': 'invalid_request_error'}
_NOT_FOUND = "Previous response with id 'resp-1' not found."
NOT_KEPT = {
    'OpenAI': (
        400,
        {
            **_KIND,
            'message': _NOT_FOUND,
            'param': 'previous_response_id',
            'code': 'previous_response_not_found',
        },
    ),
    'LiteLLM 1.116.0': (
        400,
        {
            **_KIND,
            'message': f'litellm.BadRequestError: {_NOT_FOUND} LiteLLM rebuilds this '
            "model's conversation from the LiteLLM proxy's spend logs, so ...",
            'param': 'previous_response_id',
            'code': '400',
            'provider_specific_fields': {'code': 'previous_response_not_found'},
        },
    ),
    'a gateway that hands on the code': (
        400,
        {**_KIND, 'message': 'Gone.', 'code': 'previous_response_not_found'},
    ),
    'a gateway that answers 500': (500, {'message': _NOT_FOUND}),
    'a gateway with words of its own': (404, {'message': 'No such thing here.'}),
    'a gateway that answers 400 with what vLLM said': (
        400,
        {**_KIND, 'message': "BadRequestError: Response with id 'resp-1' not found."},
    ),
    'vLLM 0.36.0': (
        404,
        {
            **_KIND,
            'message': "Response with id 'resp-1' not found.",
            'param': 'response_id',
            'code': 404,
        },
    ),
    'SGLang 1.0.1': (
        400,
        {
            **_KIND,
            'message': 'Response store is disabled. Stateful Responses require '
            '--enable-response-store on a standalone server; response storage is unavailable in PD '
            'mode.',
            'param': 'previous_response_id',
            'code': 400,
        },
    ),
    'llama.cpp, build 13849': (
        400,
        {**_KIND, 'message': "llama.cpp does not support 'previous_response_id'.", 'code': 400},
    ),
}
AGENTS = pytest.mark.parametrize('kind', ['openai', 'openai tool'])


def _refuse_the_second(
    monkeypatch: pytest.MonkeyPatch, kind: str, status: int, error: dict
) -> list:
    def respond(httpx, index):
        if index % 2:
            return httpx.Response(status, json={'error': error})
        return httpx.Response(200, json=FIRST[kind])

    return _install(monkeypatch, 'openai', respond)


@AGENTS
@pytest.mark.parametrize('server', NOT_KEPT)
def test_a_response_that_the_server_did_not_keep_is_no_verdict(
    server: str, kind: str, app: App, monkeypatch: pytest.MonkeyPatch
) -> None:
    status, error = NOT_KEPT[server]
    sent = _refuse_the_second(monkeypatch, kind, status, error)

    result, judged = _run(kind, app)

    assert (result.termination_reason, judged) == ('setup_error', False)
    assert (result.error or '').startswith(f'{RESPONSE_NOT_KEPT} (OpenAI ')
    assert (result.error or '').endswith(f'{status}: {error["message"]})')
    assert [request['body'].get('previous_response_id') for request in sent] == [None, 'resp-1']


@AGENTS
@pytest.mark.parametrize(
    'error',
    [
        {**_KIND, 'code': 'context_length_exceeded', 'message': 'Your input is too long.'},
        {**_KIND, 'message': 'The previous response held text that is not allowed.'},
        {
            **_KIND,
            'param': 'input[0].output',
            'message': f'Not allowed here: "previous_response_id: {_NOT_FOUND}"',
        },
        {
            **_KIND,
            'param': 'body.input.0.output',
            'message': f"Not valid. {{'input': 'previous_response_id: {_NOT_FOUND}'}}",
        },
    ],
    ids=['full', 'not-allowed', 'its-own-words', 'its-own-words-at-vllm'],
)
def test_any_other_refusal_after_the_first_turn_is_scored(
    error: dict, kind: str, app: App, monkeypatch: pytest.MonkeyPatch
) -> None:
    _refuse_the_second(monkeypatch, kind, 400, error)

    result, judged = _run(kind, app)

    assert (result.termination_reason, judged) == ('error', True)
    assert result.error == f'OpenAI BadRequestError 400: {error["message"]}'


@pytest.mark.parametrize('server', NOT_KEPT)
def test_a_screen_measures_nothing_behind_such_a_server(
    server: str, app: App, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Nor does it take the refusal for one of the effort level, and ask at a lower one."""
    monkeypatch.setenv('OPENAI_BASE_URL', 'http://gateway.test/v1')
    Path('gym.py').write_text(f'from tests.http_app import app_env\n\nENV = app_env({app.url!r})\n')
    status, error = NOT_KEPT[server]
    sent = _refuse_the_second(monkeypatch, 'openai tool', status, error)

    assert screen('gym.py:ENV', '--agent', 'openai-tool', '--attempts', '2') == 2

    out, err = capsys.readouterr()
    assert out.split('\t')[1:4] == ['unmeasured', '0 valid', '2 without verdict']
    assert err.startswith(f'No verdict in 2 of 2 attempts: {RESPONSE_NOT_KEPT} (OpenAI ')
    assert err.endswith(f'{status}: {error["message"]})\n')
    assert [request['body']['reasoning']['effort'] for request in sent] == ['ultra'] * 4
    _, row, _ = map(json.loads, Path('screen.jsonl').read_text(encoding='utf-8').splitlines())
    assert row['no_verdict_reasons'] == {'setup_error': 2}
    for attempt in row['attempts']:
        trace = load_trace(traces_dir() / f'{attempt["trace_id"]}.jsonl')
        assert (trace.has_verdict, trace.error) == (False, attempt['details'].split(': ', 1)[1])


def test_a_job_in_the_ui_gives_such_an_episode_no_score(
    client: TestClient, app: App, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    serve_env(monkeypatch, app_env(app.url, name='triage'))
    _refuse_the_second(monkeypatch, 'openai tool', *NOT_KEPT['vLLM 0.36.0'])

    job = start_job(client, environments=['triage'], agent='openai-tool', model='gpt-test')
    (episode,) = _stored_episodes(tmp_path, job['id'])

    assert (episode['score'], episode['termination']) == (None, 'setup_error')
    assert str(episode['error']).startswith(RESPONSE_NOT_KEPT)
