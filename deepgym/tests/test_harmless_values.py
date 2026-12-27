"""What an agent passes to its tools under `key` or `token` and is no secret stays as it was
written: whoever trains on a recorded run trains on these calls. All ids and tokens here are made
up."""

import json
from collections.abc import Callable

import pytest

from deepgym.json_redaction import redact_output
from deepgym.redaction import redact_text, redactor
from deepgym.secret_finding import secret_values

PAGE = 'CiAKGjBpNDd2Nmp2Zml2cXRwYjBpOXA'


def _claude(arguments: dict[str, str]) -> str:
    call = {'type': 'tool_use', 'id': 'toolu_01', 'name': 'x', 'input': arguments}
    return json.dumps({'type': 'assistant', 'message': {'role': 'assistant', 'content': [call]}})


def _codex(arguments: dict[str, str]) -> str:
    call = {'id': 'item_1', 'type': 'mcp_tool_call', 'tool': 'x', 'arguments': arguments}
    return json.dumps({'type': 'item.completed', 'item': call})


PLACES: dict[str, Callable[[dict[str, str]], str]] = {
    "Claude Code's output": _claude,
    "Codex's output": _codex,
    'a message': lambda arguments: f'I call the tool: {json.dumps(arguments)}',
    'printed over several lines': lambda arguments: json.dumps(arguments, indent=2),
    'code': lambda arguments: ''.join(f'call({name}="{at}")' for name, at in arguments.items()),
}


@pytest.mark.parametrize('place', PLACES)
@pytest.mark.parametrize(
    ('name', 'values'),
    {
        'key': (
            'Shift+Tab Control+ArrowRight ControlOrMeta+a alt+Page_Down ctrl+shift+F10 ctrl+plus'
            ' Control_L+space Meta+Shift+? CommandOrControl+Shift+K alt+shift++ win+alt+1'
        ),
        'keys': 'ctrl+alt+Delete super+shift+4 cmd+option+esc',
        'hotkey': 'fn+shift+Return',
        # Names with groups of one length in them, and the ids of records.
        'Key': 'last_sync_time theme.color.light docs/user/page LAST_SYNC_TIME INV0001234',
        'sort_key': 'user:name:last site__site_name 2026-12-27T10:15:00.250Z',
        'primary_key': 'C0001234 66b2f0c9e4b0a1a2b3c4d5e6 01HV8Z3Q4T5N6P7R8S9TABCDEF',
        'pageToken': f'{PAGE} eyJvZmZzZXQiOjEwfQ== page-2-of-10 EAAaBlBUOkNBVQ',
        'next_page_token': PAGE,
        'NextToken': f'{PAGE}/x+7==',
        'continuation_token': PAGE,
        'nextSyncToken': PAGE,
        'newStartPageToken': '4815162342',
        'end_cursor': f'{PAGE}==',
        'NextMarker': PAGE,
        'input_token': 'NextToken pagination_token',
        'output_token': 'NextPageToken Jobs[-1].JobId',
    }.items(),
)
def test_what_is_no_secret_stays_in_every_place(name: str, values: str, place: str) -> None:
    for value in values.split():
        text = PLACES[place]({'note': 'as read', name: value}) + '\n'
        assert redact_output(text, redactor(())) == text
        assert redact_text(text, ()) == text


def test_a_page_token_stays_in_the_call_that_passes_it_on() -> None:
    page = json.dumps({'items': [], 'next_cursor': PAGE}, indent=2)
    run = f'{page}\n{_claude({"cursor": PAGE})}\n'
    assert redact_text(run, ()) == run


@pytest.mark.parametrize(
    'line',
    [
        # A password can be anything.
        '{"password": "|ctrl+shift+p|"}',
        # No keys of a keyboard, although it begins so.
        '{"key": "|ctrl+9xQ2mL7K|"}',
        '{"key": "|tab+7K9xQ2mL|"}',
        '{"key": "|correct+horse+battery|"}',
        # Ids that are given out as keys as well, and keys in groups.
        '{"key": "|3f2504e0-4f89-11d3-9a0c-0305e82c3301|"}',
        '{"key": "|5f2c4e7a1b3d5f609f2c4e7a1b3d5f60|"}',
        '{"key": "|a6b2f0c9e4b0a1a2b3c4d5e6|"}',
        '{"key": "|SULC-MBLW-SNFH|"}',
        '{"key": "|abc1_def2_ghi3|"}',
        # The key of a service, a word for a secret in the name, or a setting of the environment.
        '{"stripe_key": "|66b2f0c9e4b0a1a2b3c4d5e6|"}',
        '{"api_key": "|last_sync_time|"}',
        '{"license_key": "|INV0001234|"}',
        'KEY=|INV0001234|',
        'HASH_KEY=|5f2c4e7a1b3d5f609f2c4e7a|',
        'export PROJECT_KEY=|AB12345678|',
        f'PAGE_TOKEN=|{PAGE}|',
        f'INPUT_TOKEN=|{PAGE}|',
        # Other tokens, and that of a page of Facebook.
        f'{{"token": "|{PAGE}|"}}',
        f'{{"sync_token": "|{PAGE}|"}}',
        f'{{"next_refresh_token": "|{PAGE}|"}}',
        f'{{"fb_page_token": "|{PAGE}|"}}',
        f'{{"page_access_token": "|{PAGE}|"}}',
        f'{{"page_token": "|EAA{4 * PAGE}|"}}',
    ],
)
def test_what_may_be_a_secret_is_found_as_before(line: str) -> None:
    before, value, after = line.split('|')
    assert any(value in found for found in secret_values([before + value + after]))
