"""Offline policy checks, including the tools real CLI versions declare."""

import json
from pathlib import Path

import pytest

from deepgym.cli_relay_policy import offline_refusal
from tests.cli_relay_tool_cases import FETCH, URL, addition, message

# Claude Code 2.1.334/2.1.346 and Codex 0.173.0/0.177.1 requests recorded against localhost.
# Each keeps every key and list length, type and role values, the top-level tool_choice value
# and the data: or remote shape of URL fields. Other strings are blank and numbers 0.
RECORDINGS = Path(__file__).with_name('fixtures') / 'relay-requests.jsonl'


def test_recorded_requests_pass_offline() -> None:
    clients = set()
    for line in RECORDINGS.read_text().splitlines():
        name, request = json.loads(line)
        clients.add(name.split('-')[0])
        body = json.dumps(request).encode()
        assert offline_refusal(body, web_search=True) is None, name
        denied = offline_refusal(body, web_search=False)
        assert bool(denied) == name.endswith('-requires-search'), name
    assert clients == {'anthropic', 'openai'}


@pytest.mark.parametrize('mode', ['auto', 'any', 'tool', 'none'])
def test_choice_modes_are_not_tool_types(mode: str) -> None:
    choice = {'type': mode, 'name': 'local'} if mode == 'tool' else {'type': mode}
    body = json.dumps({'tool_choice': choice, 'tools': [{'name': 'local'}]}).encode()
    assert offline_refusal(body, web_search=False) is None
    assert offline_refusal(json.dumps({'tools': [choice]}).encode(), web_search=False)


def test_allowed_tools_checks_each_choice() -> None:
    tools = [{'type': 'function', 'name': 'local'}]
    choice = {'type': 'allowed_tools', 'mode': 'auto', 'tools': tools}
    body = {'tool_choice': choice}
    assert offline_refusal(json.dumps(body).encode(), web_search=False) is None
    tools.append({'type': 'code_interpreter'})
    reason = offline_refusal(json.dumps(body).encode(), web_search=True)
    assert reason and 'code_interpreter' in reason


def test_only_output_text_annotations_are_provider_data() -> None:
    citation = {'type': 'url_citation', 'url': URL}
    block = {'type': 'output_text', 'annotations': [citation]}
    body = {'input': [{'role': 'assistant', 'content': [block]}]}
    assert offline_refusal(json.dumps(body).encode(), web_search=True) is None
    block['type'] = 'input_text'
    assert offline_refusal(json.dumps(body).encode(), web_search=True)


@pytest.mark.parametrize(
    'tool_type',
    [
        'clock',
        'video_read',
        'code_interpreter',
        'shell',
        'advisor_20260301',
        'browser_toolset_20260801',
        'computer_toolset_20260801',
        'future_tool',
    ],
)
def test_unknown_tool_refusal_names_type(tool_type: str) -> None:
    tool = {'type': tool_type}
    for fields in (
        {'tools': [tool]},
        {'tool_choice': tool},
        {'tools': [{'type': 'namespace', 'tools': [tool]}]},
        {'input': [{'type': 'additional_tools', 'role': 'developer', 'tools': [tool]}]},
        {'input': [{'type': 'tool_search_output', 'tools': [tool]}]},
    ):
        reason = offline_refusal(json.dumps(fields).encode(), web_search=True)
        assert reason and tool_type in reason


@pytest.mark.parametrize('role', ['user', 'assistant', 'system'])
@pytest.mark.parametrize('compacted', [False, True])
def test_message_tool_additions(role: str, compacted: bool) -> None:
    change = addition(FETCH)
    block = {'type': 'compaction', 'tool_changes': [change]} if compacted else change
    reason = offline_refusal(json.dumps(message(block, role)).encode(), web_search=True)
    assert reason and FETCH['type'] in reason


@pytest.mark.parametrize(
    'value',
    [
        pytest.param({'url': URL}, id='url'),
        pytest.param({'attachment_uri': URL}, id='uri'),
        pytest.param({'type': 'tool_use', 'action': {'url': URL}}, id='tool-use-action'),
        pytest.param({'type': 'local_shell_call', 'input': {'url': URL}}, id='shell-input'),
        pytest.param(
            {'type': 'server_tool_use', 'arguments': {'file_url': URL}}, id='server-arguments'
        ),
        pytest.param({'type': 'input_audio', 'audio_url': URL}, id='audio'),
        pytest.param(
            {'type': 'input_image', 'image_url': 'HTTPS://example.com/a.png'},
            id='upper-case-scheme',
        ),
        pytest.param({'type': 'input_file', 'file_url': 'ftp://example.com/f'}, id='ftp'),
        pytest.param(
            {'type': 'video_read_call_output', 'output': {'frames': [{'image_url': URL}]}},
            id='video-frame',
        ),
        pytest.param(
            {'type': 'video_read_call_output', 'output': {'audio': {'audio_url': URL}}},
            id='video-audio',
        ),
        pytest.param({'type': 'document', 'source': {'type': 'url', 'location': URL}}, id='source'),
    ],
)
def test_client_urls_are_refused(value: dict) -> None:
    assert offline_refusal(json.dumps({'input': [value]}).encode(), web_search=True)


def test_inline_urls_and_user_schemas_pass() -> None:
    schema = {'type': 'object', 'properties': {'endpoint': {'default_uri': URL}}}
    fields = {
        'tools': [{'type': 'function', 'parameters': schema}, {'input_schema': schema}],
        'input': [
            {'type': 'input_audio', 'audio_url': 'data:audio/wav;base64,YQ=='},
            {'type': 'apply_patch_call', 'operation': {'url': URL}},
        ],
        'text': {'format': {'type': 'json_schema', 'name': 's', 'schema': schema}},
    }
    assert offline_refusal(json.dumps(fields).encode(), web_search=False) is None


@pytest.mark.parametrize('name', ['parameters', 'input_schema', 'output_schema'])
@pytest.mark.parametrize(
    'block',
    [
        pytest.param({'type': 'input_image', 'image_url': URL}, id='image'),
        pytest.param({'type': 'input_file', 'file_url': URL}, id='file'),
    ],
)
def test_schema_named_prompt_variables_are_refused(name: str, block: dict) -> None:
    body = {'prompt': {'id': 'pmpt_1', 'variables': {name: block}}}
    assert offline_refusal(json.dumps(body).encode(), web_search=True)


@pytest.mark.parametrize(
    'fields',
    [
        pytest.param({'tools': {'type': 'function'}}, id='tools-not-list'),
        pytest.param({'tools': ['function']}, id='tool-not-object'),
        pytest.param({'tool_choice': 'web_search'}, id='choice-not-object'),
        pytest.param(
            {'input': [{'type': 'mcp_approval_response', 'approval_request_id': 'r'}]},
            id='approval-without-answer',
        ),
    ],
)
def test_malformed_declarations_are_refused(fields: dict) -> None:
    assert offline_refusal(json.dumps(fields).encode(), web_search=True)
