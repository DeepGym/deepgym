"""Streamed provider replies over in-memory transports: the real SDKs, no network, no key."""

import importlib
import json

import pytest

from deepgym.agents.providers import SDK_RETRIES

FAKE_KEY = 'sk-fake-key-not-a-secret'

BLOCK_CODES = {'cyber_policy': 400, 'bio_policy': 400, 'misalignment_policy_violation': 403}
"""What OpenAI calls the error of a request its safety system blocked, and the HTTP status it
refuses one with. Spelled out here so that a code the source loses fails its tests."""


def _sse(events: list[dict]) -> bytes:
    return b''.join(f'event: {e["type"]}\ndata: {json.dumps(e)}\n\n'.encode() for e in events)


def anthropic_sse(text: str, stop: str = 'end_turn', *, finished: bool = True) -> bytes:
    """An Anthropic message stream of one text block, ending at message_stop when *finished*."""
    delta = {'type': 'text_delta', 'text': text}
    return _anthropic({'type': 'text', 'text': ''}, delta, stop, finished)


def anthropic_tool_sse(name: str, arguments: dict) -> bytes:
    """An Anthropic message stream that stops to call one tool."""
    block = {'type': 'tool_use', 'id': 'call-1', 'name': name, 'input': {}}
    delta = {'type': 'input_json_delta', 'partial_json': json.dumps(arguments)}
    return _anthropic(block, delta, 'tool_use', True)


def _anthropic(block: dict, delta: dict, stop: str, finished: bool) -> bytes:
    start = {
        'id': 'msg',
        'type': 'message',
        'role': 'assistant',
        'model': 'test',
        'content': [],
        'stop_reason': None,
        'stop_sequence': None,
        'usage': {'input_tokens': 10, 'output_tokens': 1},
    }
    events = [
        {'type': 'message_start', 'message': start},
        {'type': 'content_block_start', 'index': 0, 'content_block': block},
        {'type': 'content_block_delta', 'index': 0, 'delta': delta},
        {'type': 'content_block_stop', 'index': 0},
        {'type': 'message_delta', 'delta': {'stop_reason': stop}, 'usage': {'output_tokens': 5}},
    ]
    return _sse([*events, {'type': 'message_stop'}] if finished else events)


def openai_sse(
    text: str,
    status: str = 'completed',
    reason: str | None = None,
    *,
    finished: bool = True,
    error: dict[str, str] | None = None,
) -> bytes:
    """A Responses stream of one message, ending with the response in *status* when
    *finished*; *reason* is an incomplete response's and *error* a failed one's. With an
    empty *text* the response ends with no output item."""
    message = {
        'type': 'message',
        'id': 'msg-1',
        'role': 'assistant',
        'status': 'completed',
        'content': [{'type': 'output_text', 'text': text, 'annotations': []}],
    }
    base = {'id': 'resp-1', 'object': 'response', 'created_at': 0, 'model': 'test'}
    final = {
        **base,
        'status': status,
        'output': [message] if text else [],
        'usage': {'input_tokens': 10, 'output_tokens': 5, 'total_tokens': 15},
        **({'incomplete_details': {'reason': reason}} if reason else {}),
        **({'error': error} if error else {}),
    }
    events = [
        {'type': 'response.created', 'response': {**base, 'status': 'in_progress', 'output': []}},
        {'type': 'response.output_text.delta', 'item_id': 'msg-1', 'output_index': 0,
         'content_index': 0, 'delta': text, 'logprobs': []},
    ]  # fmt: skip
    terminal = {'type': f'response.{status}', 'response': final}
    return _sse([*events, terminal] if finished else events)


def transport(sdk: str):
    """The HTTP package the installed *sdk* uses (httpx, or httpx2 in newer releases)."""
    base = importlib.import_module(f'{sdk}._base_client')
    return getattr(base, 'httpx2', None) or base.httpx


def install(monkeypatch: pytest.MonkeyPatch, sdk: str, status: int, body: bytes) -> list[dict]:
    """Answer every request the *sdk* client sends with *status* and *body*; return what was
    sent (each JSON body and its timeout)."""
    module = pytest.importorskip(sdk)
    httpx = transport(sdk)
    sent: list[dict] = []

    def handler(request):
        sent.append({'body': json.loads(request.content), 'timeout': request.extensions['timeout']})
        content_type = 'text/event-stream' if status == 200 else 'application/json'
        return httpx.Response(status, headers={'content-type': content_type}, content=body)

    name = 'Anthropic' if sdk == 'anthropic' else 'OpenAI'
    real = getattr(module, name)

    def client(**kwargs):
        assert kwargs == {'max_retries': SDK_RETRIES}
        transport = httpx.MockTransport(handler)
        return real(api_key=FAKE_KEY, http_client=httpx.Client(transport=transport), max_retries=0)

    monkeypatch.setattr(module, name, client)
    return sent
