"""Single-turn replies: real SDK requests over mock transports, no provider called."""

import json

import pytest

from deepgym.agents.completion import Reply, anthropic_reply, openai_reply, unanswered_result
from deepgym.agents.providers import ANTHROPIC_MAX_TOKENS, stream_cut
from tests.sdk_stubs import BLOCK_CODES, anthropic_sse, install, openai_sse

NO_TIMEOUT = {'connect': None, 'read': None, 'write': None, 'pool': None}
LONG = 'def solve():\n    return 1\n' * 5000
"""A reply long enough that any trimming would show."""


def test_anthropic_reply_streams_at_the_maximum_and_is_kept_whole(monkeypatch):
    sent = install(monkeypatch, 'anthropic', 200, anthropic_sse(LONG))

    reply = anthropic_reply('claude-test', 'Write solve().')

    assert reply.termination == 'completed' and reply.error is None
    assert reply.text == LONG
    assert reply.stop_reason == 'end_turn'
    assert reply.response['usage']['output_tokens'] == 5
    (request,) = sent
    assert request['body']['max_tokens'] == ANTHROPIC_MAX_TOKENS
    assert request['body']['stream'] is True
    assert request['body']['thinking'] == {'type': 'adaptive', 'display': 'summarized'}
    assert request['body']['output_config'] == {'effort': 'max'}
    assert request['body']['messages'] == [{'role': 'user', 'content': 'Write solve().'}]
    assert request['timeout'] == NO_TIMEOUT


@pytest.mark.parametrize(
    ('stop', 'termination'),
    [('max_tokens', 'output_limit'), ('model_context_window_exceeded', 'output_limit'),
     ('refusal', 'refusal'), ('pause_turn', 'error')],
)  # fmt: skip
def test_anthropic_reply_that_did_not_end_on_its_own_says_why(monkeypatch, stop, termination):
    install(monkeypatch, 'anthropic', 200, anthropic_sse('def solve(', stop))

    reply = anthropic_reply('claude-test', 'Write solve().')

    assert reply.termination == termination
    assert reply.text == 'def solve('
    assert reply.stop_reason == stop
    assert reply.error == f'Reply stopped: {stop}'


def test_anthropic_stream_cut_on_the_way_is_the_providers_failure(monkeypatch):
    install(monkeypatch, 'anthropic', 200, anthropic_sse('def so', finished=False))

    reply = anthropic_reply('claude-test', 'Write solve().')

    assert reply.termination == 'provider_error'
    assert reply.response['status'] == 'incomplete' and stream_cut(reply.response)
    assert reply.text == 'def so'


@pytest.mark.parametrize(
    ('status', 'kind', 'termination'),
    [(400, 'invalid_request_error', 'setup_error'), (404, 'not_found_error', 'setup_error'),
     (529, 'overloaded_error', 'provider_error'), (500, 'api_error', 'provider_error')],
)  # fmt: skip
def test_anthropic_request_without_a_reply(monkeypatch, status, kind, termination):
    body = json.dumps({'type': 'error', 'error': {'type': kind, 'message': 'no'}}).encode()
    install(monkeypatch, 'anthropic', status, body)

    reply = anthropic_reply('claude-test', 'Write solve().')

    assert reply.termination == termination
    assert reply.response == {} and reply.text == ''
    assert str(status) in reply.error


def test_openai_reply_streams_with_no_output_limit_and_is_kept_whole(monkeypatch):
    sent = install(monkeypatch, 'openai', 200, openai_sse(LONG))

    reply = openai_reply('gpt-test', 'Write solve().')

    assert reply.termination == 'completed' and reply.error is None
    assert reply.text == LONG
    assert reply.stop_reason == 'completed'
    assert reply.response['usage']['output_tokens'] == 5
    (request,) = sent
    assert request['body'] == {
        'model': 'gpt-test',
        'input': 'Write solve().',
        'reasoning': {'effort': 'max'},
        'stream': True,
    }
    assert request['timeout'] == NO_TIMEOUT


@pytest.mark.parametrize(
    ('status', 'reason', 'termination'),
    [('incomplete', 'max_output_tokens', 'output_limit'),
     ('incomplete', 'content_filter', 'refusal'), ('failed', None, 'provider_error')],
)  # fmt: skip
def test_openai_reply_that_did_not_complete_says_why(monkeypatch, status, reason, termination):
    install(monkeypatch, 'openai', 200, openai_sse('def solve(', status, reason))

    reply = openai_reply('gpt-test', 'Write solve().')

    assert reply.termination == termination
    assert reply.text == 'def solve('
    assert reply.stop_reason == (reason or status)
    assert not stream_cut(reply.response)  # OpenAI ended it: the response finished


@pytest.mark.parametrize('text', ['def solve(', ''])
@pytest.mark.parametrize('code', BLOCK_CODES)
def test_openai_reply_the_provider_failed_names_its_error(monkeypatch, code, text):
    error = {'code': code, 'message': 'This content was flagged.'}
    install(monkeypatch, 'openai', 200, openai_sse(text, 'failed', error=error))

    reply = openai_reply('gpt-test', 'Write solve().')

    failed = f'Response did not complete: failed ({code}: This content was flagged.)'
    assert reply.response['error'] == error
    if text:  # the model's own output came before the safety block: judged, like a refusal
        assert (reply.termination, reply.error) == ('safety_check', failed)
        assert unanswered_result(reply).error_type is None
    else:  # only the task came before it: no verdict, and the error says so
        failed = f'Task triggers provider safety: {failed}'
        assert (reply.termination, reply.error) == ('provider_error', failed)
        assert unanswered_result(reply).error_type == 'provider_error'
    assert unanswered_result(reply).output == f'Not graded: {failed}'


def test_openai_stream_cut_on_the_way_keeps_what_arrived(monkeypatch):
    install(monkeypatch, 'openai', 200, openai_sse('def so', finished=False))

    reply = openai_reply('gpt-test', 'Write solve().')

    assert reply.termination == 'provider_error'
    assert reply.text == 'def so'
    assert reply.response['status'] == 'incomplete' and stream_cut(reply.response)


@pytest.mark.parametrize(
    ('termination', 'judged', 'truncated'),
    [('output_limit', True, True), ('refusal', True, False), ('error', True, False),
     ('provider_error', False, False), ('setup_error', False, False)],
)  # fmt: skip
def test_a_reply_that_is_not_whole_is_never_graded_as_one(termination, judged, truncated):
    reply = Reply(response={}, text='x', stop_reason=None, termination=termination, error='why')

    result = unanswered_result(reply)

    assert result.has_verdict is judged
    assert result.score == 0 and not result.passed
    assert result.truncated is truncated
    assert result.output == 'Not graded: why'
