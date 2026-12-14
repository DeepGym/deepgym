"""The host checks provider-side tools even when the sandbox submits its own request."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import pytest

from deepgym.cli_host_login import HostRelay
from tests.cli_relay_stand_ins import (
    HOST_KEY,
    Local,
    Upstream,
    exchange,
    json_answer,
    running_relay,
)
from tests.cli_relay_tool_cases import TOOL_CASES, URL, message

INLINE = 'data:image/png;base64,YQ=='
REMOTE_FILE = {'type': 'input_file', 'file_url': URL}
REMOTE_IMAGE = {'type': 'image', 'source': {'type': 'url', 'url': URL}}
INLINE_IMAGE = {'type': 'image', 'source': {'type': 'base64', 'data': 'YQ=='}}
FILE_ID = {'type': 'input_file', 'file_id': 'file-1'}
FETCH_RESULT = {
    'type': 'web_fetch_result',
    'url': URL,
    'content': {'type': 'document', 'source': {'type': 'url', 'url': URL}},
}


def _document(image: dict) -> dict:
    return {'type': 'document', 'source': {'type': 'content', 'content': [image]}}


def _output(kind: str, output: dict | list[dict]) -> dict:
    return {'input': [{'type': kind, 'output': output}]}


def _mask(url: str) -> dict:
    return {'tools': [{'type': 'image_generation', 'input_image_mask': {'image_url': url}}]}


@pytest.mark.parametrize(
    ('provider', 'fields', 'access'),
    [
        ('openai', {'tools': [{'type': 'web_search'}]}, 'search'),
        ('openai', {'tools': [{'type': 'web_search_preview'}]}, 'search'),
        ('openai', {'tools': [{'type': 'web_search_preview_2025_03_11'}]}, 'search'),
        ('openai', {'tools': [{'type': 'function'}, {'type': 'mcp'}]}, 'online'),
        ('openai', {'tools': [{'type': 'mcp', 'server_url': URL}]}, 'online'),
        ('openai', {'tools': [{'type': 'mcp', 'connector_id': 'connector'}]}, 'online'),
        (
            'openai',
            {'tool_choice': {'type': 'allowed_tools', 'tools': [{'type': 'mcp'}]}},
            'online',
        ),
        ('anthropic', {'tools': [{'type': 'web_search_20250305'}]}, 'search'),
        ('anthropic', {'tools': [{'type': 'web_search_20260209'}]}, 'search'),
        ('anthropic', {'tools': [{'type': 'web_fetch_20250910'}]}, 'online'),
        ('anthropic', {'tools': [{'type': 'web_fetch_20260209'}]}, 'online'),
        ('anthropic', {'mcp_servers': [{'type': 'url'}]}, 'online'),
        ('openai', {'mcp_servers': []}, 'online'),
        ('anthropic', {'tools': [{'name': 'tool', 'mcp_servers': []}]}, 'online'),
        ('openai', b'{"tools":[{"type":"mcp"}],"tools":[]}', 'online'),
        ('anthropic', b'\xff', 'online'),
        ('openai', {'tools': [{'type': 'function', 'name': 'web_search'}]}, 'offline'),
        ('anthropic', {'tools': [{'name': 'Bash', 'input_schema': {'type': 'object'}}]}, 'offline'),
        pytest.param(
            'openai',
            _output('custom_tool_call_output', [REMOTE_FILE]),
            'online',
            id='custom-output-file',
        ),
        pytest.param(
            'openai',
            _output('custom_tool_call_output', [{'type': 'input_image', 'image_url': URL}]),
            'online',
            id='custom-output-image',
        ),
        pytest.param(
            'openai',
            _output('computer_call_output', {'type': 'computer_screenshot', 'image_url': URL}),
            'online',
            id='screenshot-url',
        ),
        pytest.param(
            'anthropic', message(_document(REMOTE_IMAGE)), 'online', id='document-content-url'
        ),
        pytest.param(
            'anthropic',
            message({'type': 'tool_result', 'content': [_document(REMOTE_IMAGE)]}),
            'online',
            id='tool-result-document-url',
        ),
        pytest.param(
            'openai',
            {'prompt': {'variables': {'title': 'text', 'attachment': REMOTE_FILE}}},
            'online',
            id='prompt-variable-url',
        ),
        pytest.param('openai', _mask(URL), 'online', id='image-mask-url'),
        pytest.param(
            'openai',
            {'prompt': {'variables': {'image': {'type': 'input_image', 'image_url': URL}}}},
            'online',
            id='prompt-variable-image',
        ),
        pytest.param(
            'openai', _output('function_call_output', [REMOTE_FILE]), 'online', id='function-file'
        ),
        pytest.param('openai', _mask('ftp://example.com/mask'), 'online', id='image-mask-ftp'),
        ('openai', _mask(INLINE), 'online'),
        (
            'openai',
            {'tools': [{'type': 'image_generation', 'input_image_mask': {'file_id': 'file-1'}}]},
            'online',
        ),
        (
            'openai',
            _output('computer_call_output', {'type': 'computer_screenshot', 'image_url': INLINE}),
            'offline',
        ),
        ('anthropic', message(_document(INLINE_IMAGE)), 'offline'),
        ('openai', {'prompt': {'variables': {'title': URL, 'file': FILE_ID}}}, 'offline'),
        pytest.param(
            'openai',
            {
                'input': [
                    {'type': 'function_call', 'arguments': REMOTE_FILE},
                    {'type': 'custom_tool_call', 'input': REMOTE_FILE},
                    {'type': 'computer_call', 'action': REMOTE_FILE},
                ]
            },
            'offline',
            id='model-fields',
        ),
        ('openai', {'input': [{'content': [REMOTE_FILE]}]}, 'online'),
        ('openai', {'input': [{'content': [{'type': 'input_image', 'image_url': URL}]}]}, 'online'),
        (
            'openai',
            {'input': [REMOTE_FILE], 'tools': [{'type': 'web_search'}]},
            'online',
        ),
        ('openai', {'input': [{'type': 'input_image', 'image_url': INLINE}]}, 'offline'),
        ('openai', {'input': [{'type': 'input_image', 'file_id': 'file-1'}]}, 'offline'),
        ('openai', message({'type': 'image_url', 'image_url': {'url': URL}}), 'online'),
        pytest.param(
            'openai',
            message({'type': 'image_url', 'image_url': {'url': INLINE}}),
            'offline',
            id='inline-chat-image',
        ),
        pytest.param(
            'openai',
            _output(
                'function_call_output',
                [
                    {'type': 'input_text', 'text': 'result'},
                    {'type': 'input_image', 'image_url': URL},
                ],
            ),
            'online',
            id='function-output-url',
        ),
        pytest.param(
            'openai',
            {'input': [{'type': 'local_shell_call', 'action': REMOTE_FILE}]},
            'offline',
            id='shell-action',
        ),
        ('openai', {'input': [{'file_url': URL, 'image_url': {'url': URL}}]}, 'online'),
        ('openai', {'input': [FILE_ID]}, 'offline'),
        ('openai', {'input': 'Explain file_url, image_url and source.type=url'}, 'offline'),
        (
            'anthropic',
            message({'type': 'document', 'source': {'type': 'url', 'url': URL}}),
            'online',
        ),
        ('anthropic', message(REMOTE_IMAGE), 'online'),
        pytest.param(
            'anthropic',
            {
                'messages': [
                    {'role': 'user', 'content': [{'type': 'text', 'text': 'Find files'}]},
                    {
                        'role': 'assistant',
                        'content': [
                            {
                                'type': 'tool_use',
                                'id': 'call',
                                'name': 'Glob',
                                'input': {'pattern': '*.txt', 'image_url': URL},
                            }
                        ],
                    },
                    {
                        'role': 'user',
                        'content': [
                            {'type': 'tool_result', 'tool_use_id': 'call', 'content': 'done'}
                        ],
                    },
                ],
            },
            'offline',
            id='glob-follow-up',
        ),
        *[
            pytest.param(
                'anthropic',
                message(
                    {
                        'type': kind,
                        'input': {
                            'type': 'document',
                            'source': {'type': 'url', 'url': URL},
                            'file_url': URL,
                            'image_url': URL,
                        },
                    },
                    role='assistant',
                ),
                'offline',
                id=f'{kind}-arguments',
            )
            for kind in ('tool_use', 'server_tool_use', 'mcp_tool_use')
        ],
        pytest.param(
            'anthropic',
            message({'type': 'tool_result', 'content': [REMOTE_IMAGE]}),
            'online',
            id='tool-result-url',
        ),
        pytest.param(
            'anthropic',
            message({'type': 'web_fetch_tool_result', 'content': FETCH_RESULT}, role='assistant'),
            'online',
            id='web-fetch-document-url',
        ),
        (
            'anthropic',
            {'system': [{'type': 'document', 'source': {'type': 'url', 'url': URL}}]},
            'online',
        ),
        ('anthropic', message(INLINE_IMAGE), 'offline'),
        (
            'anthropic',
            {'system': [{'type': 'text', 'text': 'file_url, image_url, source and url'}]},
            'offline',
        ),
        *TOOL_CASES,
    ],
)
def test_offline_relay(
    tmp_path: Path,
    serve: Callable[..., Upstream],
    provider: str,
    fields: dict | bytes,
    access: Literal['offline', 'search', 'online'],
) -> None:
    upstream = serve(json_answer())
    if provider == 'anthropic':
        relay = HostRelay('anthropic', upstream.url, {'x-api-key': HOST_KEY}, {}, (), None)
        auth = b'x-api-key: deepgym-host-relay'
        payload = {'messages': [{'role': 'user', 'content': 'Explain web_fetch_20250910'}]}
    else:
        relay = HostRelay(
            'openai', f'{upstream.url}/v1', {'authorization': f'Bearer {HOST_KEY}'}, {}, (), None
        )
        auth = b'Authorization: Bearer deepgym-host-relay'
        payload = {'input': 'Explain web_search and mcp_servers'}
    body = (
        fields
        if isinstance(fields, bytes)
        else json.dumps({'model': 'm-1', **payload, **fields}).encode()
    )
    request = (
        b'POST %s HTTP/1.1\r\n%s\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n'
        b'Content-Length: %d\r\n\r\n%s' % (relay.paths[0].encode(), auth, len(body), body)
    )
    local = Local()
    with running_relay(upstream.url, tmp_path, local, relay) as (port, _):
        for policy in ('offline', 'search', 'online'):
            local.cli_web_search = policy == 'search'
            local.cli_internet = policy == 'online'
            answer = exchange(port, request)
            if isinstance(fields, bytes) or (
                policy != 'online' and access not in ('offline', policy)
            ):
                assert answer.startswith(b'HTTP/1.1 403') and upstream.requests == []
                if isinstance(fields, bytes):
                    return
                continue
            assert answer.startswith(b'HTTP/1.1 200')
            (received,) = upstream.requests
            assert received.endswith(body) and HOST_KEY.encode() in received
            upstream.requests.clear()
