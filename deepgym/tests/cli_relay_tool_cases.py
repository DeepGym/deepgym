"""Provider tool declarations and permissions for the offline relay matrix."""

import pytest

URL = 'https://example.com/file'
ALLOWLIST = {'type': 'allowlist', 'allowed_domains': ['example.com']}
HOSTED = {'type': 'container_auto', 'network_policy': ALLOWLIST}
SEARCH = {'type': 'web_search_20260318', 'name': 'web_search'}
FETCH = {'type': 'web_fetch_20260318', 'name': 'web_fetch'}


def addition(tool: dict) -> dict:
    return {'type': 'tool_addition', 'tool': {'type': 'tool_definition', 'definition': tool}}


def message(block: dict, role: str = 'user') -> dict:
    return {'messages': [{'role': role, 'content': [block]}]}


TOOL_CASES = [
    pytest.param(
        'openai',
        {
            'input': [
                {'type': 'additional_tools', 'role': 'developer', 'tools': [{'type': 'web_search'}]}
            ]
        },
        'search',
        id='input-adds-search',
    ),
    pytest.param(
        'openai',
        {'input': [{'type': 'tool_search_output', 'tools': [{'type': 'mcp', 'server_url': URL}]}]},
        'online',
        id='input-loads-mcp',
    ),
    pytest.param(
        'openai',
        {
            'input': [
                {
                    'type': 'tool_search_output',
                    'tools': [{'type': 'shell', 'environment': HOSTED}],
                }
            ]
        },
        'online',
        id='loaded-shell-allowlist',
    ),
    pytest.param(
        'openai',
        {
            'input': [
                {
                    'type': 'additional_tools',
                    'role': 'developer',
                    'tools': [{'type': 'image_generation', 'input_image_mask': {'image_url': URL}}],
                }
            ]
        },
        'online',
        id='added-mask-url',
    ),
    *[
        pytest.param(
            'openai',
            {'tools': [{'type': kind, field: {'type': mode, **settings}}]},
            'online',
            id=f'{kind}-{case}',
        )
        for kind, field, mode in (
            ('code_interpreter', 'container', 'auto'),
            ('shell', 'environment', 'container_auto'),
        )
        for case, settings in (
            ('allowlist', {'network_policy': ALLOWLIST}),
            ('disabled', {'network_policy': {'type': 'disabled'}}),
            ('absent', {}),
        )
    ],
    pytest.param(
        'openai',
        {
            'tools': [
                {'type': 'code_interpreter', 'container': 'cntr_1'},
                {
                    'type': 'shell',
                    'environment': {'type': 'container_reference', 'container_id': 'cntr_2'},
                },
            ]
        },
        'online',
        id='container-ids',
    ),
    pytest.param(
        'openai',
        {'tool_choice': {'type': 'web_search_preview'}},
        'search',
        id='choice-search',
    ),
    pytest.param(
        'openai',
        {'tool_choice': {'type': 'mcp', 'server_label': 'remote'}},
        'online',
        id='choice-mcp',
    ),
    pytest.param(
        'openai',
        {'tools': [{'type': 'mcp', 'server_label': 'remote', 'tunnel_id': 'tunnel_1'}]},
        'online',
        id='mcp-tunnel',
    ),
    pytest.param(
        'openai',
        {'tools': [{'type': 'web_search_2025_08_26', 'external_web_access': True}]},
        'search',
        id='external-search',
    ),
    pytest.param(
        'openai',
        {'tools': [{'type': 'web_search', 'external_web_access': False}]},
        'search',
        id='cached-search',
    ),
    *[
        pytest.param(
            'openai',
            {
                'input': [
                    {'type': 'mcp_approval_response', 'approval_request_id': 'r', 'approve': ok}
                ]
            },
            'online' if ok else 'offline',
            id='approve-mcp' if ok else 'decline-mcp',
        )
        for ok in (True, False)
    ],
    pytest.param(
        'anthropic',
        {
            'mcp_servers': [
                {
                    'name': 'remote',
                    'type': 'url',
                    'url': URL,
                    'tool_configuration': {'enabled': True, 'allowed_tools': ['lookup']},
                }
            ],
            'tools': [{'type': 'mcp_toolset', 'mcp_server_name': 'remote'}],
        },
        'online',
        id='mcp-toolset',
    ),
    pytest.param('anthropic', {'tools': [SEARCH]}, 'search', id='dated-search'),
    pytest.param('anthropic', {'tools': [FETCH]}, 'online', id='dated-fetch'),
    pytest.param(
        'anthropic',
        {'tools': [{'type': 'web_fetch_20260309', 'name': 'web_fetch'}]},
        'online',
        id='fetch-march-9',
    ),
    pytest.param('anthropic', message(addition(SEARCH), 'assistant'), 'search', id='inline-search'),
    pytest.param(
        'anthropic',
        message(
            {'type': 'compaction', 'content': 'summary', 'tool_changes': [addition(FETCH)]},
            'assistant',
        ),
        'online',
        id='compacted-fetch',
    ),
    pytest.param(
        'anthropic',
        message(addition({'name': 'web_fetch', 'input_schema': {'type': 'object'}}), 'assistant'),
        'offline',
        id='inline-local-function',
    ),
    pytest.param(
        'anthropic',
        message(
            {'type': 'tool_use', 'name': 'local', 'id': 't', 'input': addition(FETCH)}, 'assistant'
        ),
        'offline',
        id='tool-input-is-data',
    ),
]
