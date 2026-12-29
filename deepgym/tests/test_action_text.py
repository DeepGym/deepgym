"""Half a character (a lone surrogate, such as half an emoji) in what an agent does or says: JSON
can write one, UTF-8 can't. U+FFFD takes its place before the action runs, so the sandbox runs what
the trace shows, and the episode is stored like any other."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest

from deepgym import DeepGym
from deepgym.agents import OpenAIToolAgent
from deepgym.agents.base import Budget
from deepgym.console import record_episode
from deepgym.console.episode_store import EpisodeStore
from deepgym.exceptions import ActionError
from deepgym.models import Action
from deepgym.traces import AgentMeta, Trace, TracedSession, TraceMessage
from tests.agents.test_api import _install, function_call, response
from tests.http_app import App, app_env

_HALF, _WHOLE = 'cut \ud83d', 'cut \N{REPLACEMENT CHARACTER}'
_SAYS_THE_REPLY = """import json, os
with open(os.environ['DEEPGYM_FINAL_REPLY'], encoding='utf-8') as file:
    print(json.dumps({'score': 1.0, 'passed': True, 'details': file.read()}))
"""


@pytest.fixture
def tr(app: App, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TracedSession]:
    """A started episode with a shell and the tool of *app*."""
    monkeypatch.setenv('DEEPGYM_TRACES_DIR', str(tmp_path))
    allowed = frozenset({'bash', 'code', 'write_file', 'tool', 'done'})
    env = app_env(app.url, final_verifier_code=_SAYS_THE_REPLY)
    env = env.model_copy(update={'allowed_actions': allowed})
    with DeepGym(mode='local').trace(env, AgentMeta(name='a', model='m')) as tr:
        tr.start()
        yield tr


def _stored(tr: TracedSession, folder: Path) -> Trace:
    """The trace of *tr* as the store of episodes gives it back."""
    episode = record_episode(tr.trace, db_path=folder / 'console.db')
    return EpisodeStore(folder / 'console.db').get(episode).trace


@pytest.mark.parametrize(
    ('text', 'runs'),
    [(_HALF, _WHOLE), (f'{_HALF}\ude00', 'cut \N{GRINNING FACE}')],
    ids=['half', 'cut-in-two'],
)
@pytest.mark.parametrize(
    ('kind', 'command'), [('bash', "echo '{}'"), ('code', "print('{}')")], ids=['bash', 'code']
)
def test_a_command_runs_as_the_trace_shows_it(
    kind: str, command: str, text: str, runs: str, tr: TracedSession, tmp_path: Path
) -> None:
    tr.step(Action(action_type=kind, content=command.format(text)))

    (step,) = _stored(tr, tmp_path).steps
    assert step.action.content == command.format(runs)
    assert step.observation.content == f'{runs}\n'


def test_a_file_is_written_as_the_trace_shows_it(tr: TracedSession, tmp_path: Path) -> None:
    tr.step(Action(action_type='write_file', path=_HALF, content=_HALF))
    tr.step(Action(action_type='bash', content='ls; cat *'))

    written, seen = _stored(tr, tmp_path).steps
    assert (written.action.path, written.action.content) == (_WHOLE, _WHOLE)
    assert seen.observation.content == f'{_WHOLE}\n{_WHOLE}'


def test_a_tool_is_called_as_the_trace_shows_it(
    tr: TracedSession, app: App, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Here the call is JSON that a model wrote, and the tool's answer repeats what was sent."""
    call = {'method': 'POST', 'path': '/rest/bug/7/comment', 'body': {_HALF: [_HALF]}}
    reply = response(function_call('tracker', call))
    _install(monkeypatch, 'openai', lambda httpx, _: httpx.Response(200, json=reply))
    start = tr.trace.initial_observation

    OpenAIToolAgent('m').run(tr, start, task='Triage it.', budget=Budget(max_turns=1))

    (step,) = _stored(tr, tmp_path).steps
    (request,) = app.requests
    answer = json.loads(step.observation.content)
    assert step.action.arguments['body'] == {_WHOLE: [_WHOLE]}
    assert json.loads(request['body']) == answer['request']['body'] == {_WHOLE: [_WHOLE]}


def test_the_final_reply_is_graded_as_the_trace_shows_it(tr: TracedSession, tmp_path: Path) -> None:
    tr.step(Action(action_type='done', content=_HALF))
    graded = tr.score().output

    (step,) = _stored(tr, tmp_path).steps
    assert (graded, step.action.content) == (_WHOLE, _WHOLE)


def test_a_message_and_a_refused_call_are_stored(tr: TracedSession, tmp_path: Path) -> None:
    said = TraceMessage(role='assistant', content=_HALF)

    with pytest.raises(ActionError, match='tool'):
        tr.step(Action(action_type='tool', tool=_HALF), [said])

    (step,) = _stored(tr, tmp_path).steps
    assert (step.action.tool, step.messages[0].content) == (_WHOLE, _WHOLE)
