"""A stand-in OpenAI model on 127.0.0.1 for the real Codex, and a closed proxy: no model call, no
key and no network leave the machine."""

import json
import subprocess
from collections.abc import Sequence
from pathlib import Path

from tests.claude_stand_in import Answering, served

_PROMPT = 'Go on.'
_ALLOWED = {
    **{'risk_level': 'low', 'user_authorization': 'high'},
    **{'outcome': 'allow', 'rationale': 'It may.'},
}


def _says(text: str) -> dict:
    content = [{'type': 'output_text', 'text': text, 'annotations': []}]
    return {'type': 'message', 'id': 'msg', 'role': 'assistant', 'content': content}


class _Model(Answering):
    """Asks for each of *orders*, the text of one call of Codex's tool `exec`, one per turn, then
    ends the turn. A request of any other session is Codex asking a model whether the agent may
    do something: it is written down in *asked*, and the answer is yes."""

    orders: Sequence[str]
    asked: list[str]

    def do_GET(self) -> None:  # noqa: N802
        self.send('application/json', b'{}', 426)  # Codex asks for a WebSocket first.

    def do_POST(self) -> None:  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers.get('content-length') or 0)) or b'{}')
        items = body.get('input') or []
        texts = [part.get('text') for item in items for part in item.get('content') or []]
        done = sum(item.get('type') == 'custom_tool_call_output' for item in items)
        if _PROMPT not in texts:
            self.asked.append(json.dumps(items[-1:]))
            item = _says(json.dumps(_ALLOWED))
        elif done < len(self.orders):
            call = {'type': 'custom_tool_call', 'id': f'ctc_{done}', 'call_id': f'call_{done}'}
            item = {**call, 'name': 'exec', 'input': self.orders[done]}
        else:
            item = _says('Done.')
        counted = {'input_tokens': 1, 'output_tokens': 1, 'total_tokens': 2}
        events = [
            {'type': 'response.created', 'response': {'id': 'resp'}},
            {'type': 'response.output_item.done', 'output_index': 0, 'item': item},
            {'type': 'response.completed', 'response': {'id': 'resp', 'usage': counted}},
        ]
        stream = ''.join(f'event: {e["type"]}\ndata: {json.dumps(e)}\n\n' for e in events)
        self.send('text/event-stream', stream.encode())


def run_codex(
    options: Sequence[str], workspace: Path, env: dict[str, str], *orders: str
) -> list[str]:
    """Run the real Codex with *options* and the environment *env* of a build that has ended,
    and a model that asks for each of *orders*. Return what else Codex asked a model."""
    asked: list[str] = []
    with served(type('Model', (_Model,), {'orders': orders, 'asked': asked})) as (url, proxies):
        command = [*options, '-c', f'openai_base_url="{url}/v1"', '--', _PROMPT]
        subprocess.run(
            command,
            cwd=workspace,
            env=env | proxies,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=True,
        )
    return asked
