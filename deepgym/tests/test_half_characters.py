"""An answer is graded and a grade is stored like any other when its text holds half a character (a
lone surrogate, such as half an emoji): JSON can write one, UTF-8 can't, so U+FFFD takes its place.
``test_action_text.py`` has the same for what an agent does."""

import asyncio
import inspect
import json
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from deepgym import AsyncDeepGym, DeepGym, load_environment
from deepgym.api import routes
from deepgym.api.app import app
from deepgym.api.deps import ServerDeepGym, get_deepgym
from deepgym.console import record_episode
from deepgym.console.episode_store import EpisodeStore
from deepgym.console.run_store import RunStore
from deepgym.console.schemas import RunSpec
from deepgym.harbor.reward_file import reward_result
from deepgym.integrations.openrlhf import create_openrlhf_router
from deepgym.integrations.reward import RewardFunction
from deepgym.models import Action, Environment, MultiTurnEnvironment, RunResult, VerifierResult
from deepgym.rubric import Rubric, RubricReward, openai_judge
from deepgym.sandboxes import ExecResult
from deepgym.traces import AgentMeta
from tests.single_turn_support import single_turn
from tests.test_rubric import _chat_reply

_HALF, _WHOLE = 'cut \ud83d', 'cut \N{REPLACEMENT CHARACTER}'


def _grade(text: str) -> dict[str, object]:
    return {
        'score': 0.5,
        'passed': False,
        'details': text,
        'metrics': {text: [text]},
        'cases': [{'id': text, 'passed': False, 'error': text}],
    }


_VERIFIER = f'print({json.dumps(_grade(_HALF))!r})\nraise SystemExit(1)\n'


def _kept(result: RunResult) -> dict[str, object]:
    cases = [case.model_dump(include={'id', 'passed', 'error'}) for case in result.cases or ()]
    fields = {'score': result.score, 'passed': result.passed, 'details': result.output}
    return {**fields, 'metrics': result.metrics, 'cases': cases}


def test_a_run_is_stored(tmp_path: Path) -> None:
    result = DeepGym(mode='local').run(Environment(task='t', verifier_code=_VERIFIER), 'x = 1\n')
    store = RunStore(tmp_path / 'console.db')
    spec = RunSpec(environment='e', solution='x = 1\n', reference=False, environment_sha256='h')
    (run,) = store.create_group([spec], 'local', 'local')

    store.complete(run.id, result, 1.0)

    assert _kept(store.get(run.id).result) == _grade(_WHOLE)


def test_a_traced_episode_is_stored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('DEEPGYM_TRACES_DIR', str(tmp_path))
    env = MultiTurnEnvironment(
        task='t', step_verifier_code=_VERIFIER, final_verifier_code=_VERIFIER
    )
    with DeepGym(mode='local').trace(env, AgentMeta(name='a', model='m')) as tr:
        tr.start()
        tr.step(Action(action_type='bash', content='true'))
        tr.score()

    episode = record_episode(tr.trace, db_path=tmp_path / 'console.db')

    kept = EpisodeStore(tmp_path / 'console.db').get(episode)
    assert _kept(kept.result) == _grade(_WHOLE)
    assert kept.trace.steps[0].step_verifier == {**_grade(_WHOLE), 'exit_code': 1}


def _env_for(text: str) -> Environment:
    """An environment whose verifier passes an answer that reads as *text*."""
    verifier = f"def verify(path):\n    return open(path, encoding='utf-8').read() == {text!r}\n"
    return Environment(task='t', verifier_code=verifier)


def _run(client: type[DeepGym | AsyncDeepGym], env: Environment, answer: str | bytes) -> RunResult:
    run = client(mode='local').run(env, answer)
    return asyncio.run(run) if inspect.iscoroutine(run) else run


@pytest.mark.parametrize('client', [DeepGym, AsyncDeepGym])
@pytest.mark.parametrize(
    ('answer', 'read'),
    [
        (_HALF, _WHOLE),
        (f'{_HALF}\ude00', 'cut \N{GRINNING FACE}'),
        ('low first \ude00\ud83d', 'low first \N{REPLACEMENT CHARACTER}\N{REPLACEMENT CHARACTER}'),
        (b'x = 1', 'x = 1'),
    ],
    ids=['half', 'cut-in-two', 'wrong-order', 'bytes'],
)
def test_an_answer_is_graded(
    client: type[DeepGym | AsyncDeepGym], answer: str | bytes, read: str
) -> None:
    assert _run(client, _env_for(read), answer).score == 1.0


def test_the_block_that_holds_it_is_still_the_answer() -> None:
    """An alias defines a name only in code that parses, and half a character kept it from that."""
    answer = """```python
reverse_string = lambda s: s[::-1]  # \ud83d
```
Test:
```python
assert reverse_string('ab') == 'ba'
```"""
    score = RewardFunction(load_environment('reverse_string'), DeepGym(mode='local'))

    assert score([answer]) == [1.0]


def _post(client: TestClient, path: str, body: dict[str, object]) -> dict[str, object]:
    """What *client* answers to *body*, sent with half a character as an escape, as clients do."""
    headers = {'Content-Type': 'application/json'}
    response = client.post(path, content=json.dumps(body), headers=headers)
    assert response.status_code == 200, response.text
    return response.json()


def test_an_answer_sent_to_the_api_is_graded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('DEEPGYM_NO_AUTH', 'true')
    monkeypatch.delenv('DEEPGYM_API_KEY', raising=False)
    monkeypatch.setitem(app.dependency_overrides, get_deepgym, lambda: ServerDeepGym(mode='local'))
    env = _env_for(_WHOLE)
    monkeypatch.setitem(routes._environments, 'registered', env)
    client, sent = TestClient(app), env.model_dump(include={'task', 'verifier_code'})

    alone = _post(client, '/v1/run', {'environment': sent, 'model_output': _HALF})
    registered = _post(client, '/v1/environments/registered/run', {'model_output': _HALF})

    assert (alone['score'], registered['score']) == (1.0, 1.0)


@pytest.mark.parametrize('field', ['query', 'outputs'])
def test_answers_that_openrlhf_sends_are_graded(field: str) -> None:
    """Also the answer beside it: a refused text used to cost the whole request its rewards."""
    server = FastAPI()
    dg = DeepGym(mode='local')
    server.include_router(create_openrlhf_router(_env_for(_WHOLE), dg, infra_failure_score='nan'))
    body = {'prompts': ['', ''], field: [_HALF, 'wrong']}

    assert _post(TestClient(server), '/reward/score', body)['rewards'] == [1.0, 0.0]


def test_a_single_turn_reply_is_graded_and_stored(tmp_path: Path) -> None:
    trace, grade = single_turn(DeepGym(mode='local'), _env_for(_WHOLE), _HALF)

    episode = record_episode(trace, db_path=tmp_path / 'console.db')

    (step,) = EpisodeStore(tmp_path / 'console.db').get(episode).trace.steps
    assert (grade.score, step.action.content) == (1.0, _WHOLE)
    assert _WHOLE in step.messages[1].content


def test_an_answer_is_judged_by_a_rubric(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('JUDGE_KEY', 'k')
    seen: dict[str, object] = {}
    judge = openai_judge(
        'm',
        base_url='https://judge.test/v1',
        key_env='JUDGE_KEY',
        transport=_chat_reply('stop', seen),
    )

    result = RubricReward('t', Rubric.load([['It says cut', 1]]), judge).grade(_HALF)

    asked = json.loads(seen['payload']['messages'][1]['content'])
    assert (result.score, asked['answer']) == (1.0, _WHOLE)


def test_the_names_in_a_harbor_reward_are_stored() -> None:
    """The score is still the mean of both numbers, though their names now read the same."""
    rewards = json.dumps({_HALF: 1, 'cut \udc00': 0})

    verdict = reward_result(f'reward.json\n{rewards}\n', ExecResult(0, ''))

    assert VerifierResult.model_validate_json(verdict.model_dump_json()) == verdict
    assert (verdict.score, verdict.reward_components) == (0.5, {_WHOLE: 0.0})
    assert f'the mean of {_WHOLE}, {_WHOLE}, ' in verdict.details
