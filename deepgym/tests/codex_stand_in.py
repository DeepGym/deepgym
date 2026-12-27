"""A stand-in OpenAI model on 127.0.0.1 for the real Codex, and a closed proxy: no model call, no
key and no network leave the machine."""

import json
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

from deepgym.cli_codex_login import toml_value
from deepgym.factory.stand_in_model import Answering, served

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
    ends the turn. Each request of the agent's goes to *requests*. A request of any other session
    is Codex asking a model whether the agent may do something: it is written down in *asked*,
    and the answer is yes."""

    orders: Sequence[str]
    requests: list[dict]
    asked: list[dict]

    def do_GET(self) -> None:  # noqa: N802
        self.send('application/json', b'{}', 426)  # Codex asks for a WebSocket first.

    def do_POST(self) -> None:  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers.get('content-length') or 0)) or b'{}')
        items = body.get('input') or []
        texts = [part.get('text') for item in items for part in item.get('content') or []]
        done = sum(item.get('type') == 'custom_tool_call_output' for item in items)
        (self.requests if _PROMPT in texts else self.asked).append(body)
        if _PROMPT not in texts:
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


class Ran(NamedTuple):
    """A run of the CLI: the agent's requests to its model, what else Codex asked a model, each
    whole, the first line of each request to another host, and what the CLI printed."""

    requests: list[dict]
    asked: list[dict]
    refused: list[str]
    done: subprocess.CompletedProcess[str]


def run_codex(
    options: Sequence[str],
    workspace: Path,
    env: dict[str, str],
    *orders: str,
    own_provider: bool = False,
) -> Ran:
    """Run the real Codex with *options* and the environment *env*, those of a build that has
    ended or of an agent's run, and a model that asks for each of *orders*. With *own_provider*
    the options define the model's provider, as the host relay's can, and Codex calls it at
    once. OpenAI's it tries over a WebSocket first, for some seconds."""
    kept: dict[str, list[dict]] = {'requests': [], 'asked': []}
    with served(type('Model', (_Model,), {'orders': orders, **kept})) as (url, proxies, refused):
        there = ['-c', f'openai_base_url="{url}/v1"']
        if own_provider:
            settings = {'name': 'own', 'base_url': f'{url}/v1', 'env_key': 'CODEX_API_KEY'}
            settings['supports_standalone_web_search'] = True  # as OpenAI's does
            there = ['-c', 'model_provider="own"']
            there += ['-c', f'model_providers.own={toml_value(settings)}']
        done = subprocess.run(
            [*options, *there, '--', _PROMPT],
            cwd=workspace,
            env=env | proxies,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=True,
        )
    return Ran(**kept, refused=refused, done=done)
