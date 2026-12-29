"""A grade is stored like any other when its text holds half a character (a lone surrogate, such
as half an emoji): JSON can write one, UTF-8 can't, so U+FFFD takes its place."""

import json
from pathlib import Path

import pytest

from deepgym import DeepGym
from deepgym.console import record_episode
from deepgym.console.episode_store import EpisodeStore
from deepgym.console.run_store import RunStore
from deepgym.console.schemas import RunSpec
from deepgym.models import Action, Environment, MultiTurnEnvironment, RunResult
from deepgym.traces import AgentMeta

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
