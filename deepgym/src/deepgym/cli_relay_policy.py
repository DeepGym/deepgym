"""Offline checks the host performs before signing a CLI request."""

from __future__ import annotations

from typing import TYPE_CHECKING

from deepgym.json_reading import json_object

if TYPE_CHECKING:
    from pydantic import JsonValue

# Claude Code omits the type on custom tools. Codex also groups local tools in
# namespaces and searches deferred definitions, which we check when they arrive.
_TOOL_TYPES = frozenset({'function', 'custom', 'namespace', 'tool_search'})
_CHOICE_MODES = frozenset({'auto', 'any', 'tool', 'none', 'allowed_tools'})
_INVALID = 'Offline agents require a JSON object with valid tool declarations'

# Only skip model output on the block types that actually declare the field.
_MODEL_FIELDS = {
    'annotations': ('output_text',),
    'input': ('tool_use', 'server_tool_use', 'mcp_tool_use', 'custom_tool_call'),
    'arguments': (
        'function_call',
        'mcp_call',
        'mcp_approval_request',
        'multi_agent_call',
        'tool_search_call',
    ),
    'action': (
        'computer_call',
        'image_generation_call',
        'local_shell_call',
        'multi_agent_call',
        'multi_agent_call_output',
        'shell_call',
        'web_search_call',
    ),
    'actions': ('computer_call',),
    'operation': ('apply_patch_call',),
}


def offline_refusal(body: bytes, *, web_search: bool) -> str | None:
    """Return a reason for HTTP 403, or None to forward the original bytes."""
    try:
        request = json_object(body.decode())
    except UnicodeDecodeError:
        return _INVALID
    if request is None:
        return _INVALID

    refusal = None
    pending: list[tuple[JsonValue, bool]] = [(request, False)]
    while pending:
        item, is_tool = pending.pop()
        if not isinstance(item, dict):
            if is_tool:
                return _INVALID
            if isinstance(item, list):
                pending.extend((child, False) for child in item)
            continue

        kind = item.get('type')
        if is_tool and 'type' in item:
            if not isinstance(kind, str):
                return _INVALID
            selector = item is request.get('tool_choice') and kind in _CHOICE_MODES
            if not (
                selector or kind in _TOOL_TYPES or (web_search and kind.startswith('web_search'))
            ):
                return f'Offline agents cannot use tool type {kind}'
        if 'mcp_servers' in item or (
            kind == 'mcp_approval_response' and item.get('approve') is not False
        ):
            return 'Offline agents cannot use MCP servers or approve MCP calls'

        for field, value in item.items():
            if item is not request and kind in _MODEL_FIELDS.get(field, ()):
                continue
            if (is_tool and field in ('input_schema', 'output_schema', 'parameters')) or (
                field == 'schema' and kind == 'json_schema'
            ):
                continue
            if field == 'url' or field.endswith(('_url', '_uri')):
                if isinstance(value, str) and not value.startswith('data:'):
                    refusal = f'Offline agents cannot use a remote {field}'
            if field == 'source' and isinstance(value, dict) and value.get('type') == 'url':
                refusal = 'Offline agents cannot use URL sources'

            if field == 'tools' and (
                item is request or is_tool or kind in ('additional_tools', 'tool_search_output')
            ):
                if not isinstance(value, list):
                    return _INVALID
                pending.extend((tool, True) for tool in value)
            elif field == 'tool_choice' and item is request:
                if value not in ('auto', 'none', 'required'):
                    pending.append((value, True))
            elif isinstance(value, (list, dict)):
                pending.append((value, field == 'definition' and kind == 'tool_definition'))
    return refusal
