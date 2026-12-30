"""Slips in a call: a batch given as one text, and a model's whole reply given as the answer."""

from collections.abc import Callable
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from deepgym.async_core import AsyncDeepGym
from deepgym.core import DeepGym
from deepgym.gym import AsyncDeepGymEnv, DeepGymEnv
from deepgym.integrations.reward import AsyncRewardFunction, RewardFunction
from deepgym.integrations.verl import extract_code, make_verl_reward_fn
from deepgym.models import Environment, VerifierResult
from deepgym.rubric import Rubric, RubricReward
from deepgym.sandbox import ExecutionResult
from tests.test_qa_mutants import needs_sandbox

_HINT = (
    "If this is a model's whole reply, take the answer out of it first: extract_code(reply, env) "
    'from deepgym.integrations.verl.'
)
_TWICE = 'def twice(n):\n    return 2 * n\n'
_FENCED = f'```python\n{_TWICE}```'
_LOAD = 'from deepgym_solution import load_solution\n\n\ndef verify(path):\n'
_CALLS = f'{_LOAD}    return float(load_solution(path).twice(4) == 8)\n'
_READS = 'import json\n\n\ndef verify(path):\n    return float(json.load(open(path)) == [8])\n'


def _env(verifier: str = _CALLS) -> Environment:
    return Environment(task='Write `twice(n)`.', verifier_code=verifier)


@pytest.mark.parametrize('text', [_TWICE, ''])
@pytest.mark.parametrize(
    'score',
    [
        lambda env, dg, text: dg.run_batch(env, text),
        lambda env, dg, text: DeepGymEnv(env, dg=dg).step_batch(text),
        lambda env, dg, text: RewardFunction(env, dg)(text),
        lambda env, dg, text: make_verl_reward_fn(env, dg)({'responses': text}),
        lambda env, dg, text: RubricReward('task', Rubric.load([['It is right', 1]]), dg.run)(text),
    ],
    ids=['run_batch', 'step_batch', 'RewardFunction', 'verl', 'RubricReward'],
)
def test_one_text_is_no_batch(
    score: Callable[[Environment, DeepGym, str], object],
    text: str,
    local_dg: DeepGym,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started: list[object] = []
    monkeypatch.setattr(local_dg, 'run', lambda *asked, **_: started.append(asked))

    with pytest.raises(
        TypeError, match=r'takes a list of answers, not one text: pass it as \[text\]'
    ):
        score(_env(), local_dg, text)
    assert not started


@pytest.mark.parametrize('text', [_TWICE, ''])
@pytest.mark.parametrize(
    'score',
    [
        lambda env, dg, text: dg.run_batch(env, text),
        lambda env, dg, text: AsyncDeepGymEnv(env, dg=dg).step_batch(text),
        lambda env, dg, text: AsyncRewardFunction(env, dg)(text),
    ],
    ids=['run_batch', 'step_batch', 'AsyncRewardFunction'],
)
async def test_one_text_is_no_batch_of_the_async_client(
    score: Callable, text: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    dg = AsyncDeepGym(mode='local')
    monkeypatch.setattr(dg, 'run', run := AsyncMock())

    with pytest.raises(TypeError, match='not one text'):
        await score(_env(), dg, text)
    run.assert_not_called()


@needs_sandbox
@pytest.mark.parametrize(
    ('verifier', 'reply'),
    [
        (_CALLS, _FENCED),
        (_CALLS, f'Here is it:\n\n{_FENCED}\n\nIt works for every number.'),
        (_CALLS, f"<think>\nIt's 2 * n.\n</think>\n{_FENCED}"),
        (_CALLS, f' Sure.\n\n{_FENCED}'),  # an IndentationError
        (_CALLS, f'{_TWICE}<|im_end|>'),
        (_READS, '```json\n[8]\n```'),
    ],
)
def test_the_error_of_a_whole_reply_names_what_takes_the_answer_out(
    verifier: str, reply: str, local_dg: DeepGym
) -> None:
    env = _env(verifier)
    result = local_dg.run(env, reply)

    error, hint = result.output.splitlines()
    assert error.startswith('The verifier crashed handling the solution: ')
    assert (hint, result.score, result.error_type) == (_HINT, 0.0, 'solution_error')
    assert local_dg.run(env, extract_code(reply, env)).score == 1.0


_CASE = (
    f'{_LOAD}    try:\n        ok, error = load_solution(path).twice(4) == 8, None\n'
    "    except Exception as exc:\n        ok, error = False, f'{type(exc).__name__}: {exc}'\n"
    "    case = {'id': '4', 'passed': ok, 'error': error}\n"
    "    return {'score': float(ok), 'passed': ok, 'details': DETAILS, 'cases': [case]}\n"
)


@needs_sandbox
@pytest.mark.parametrize(('details', 'output'), [("'0 of 1'", f'0 of 1\n{_HINT}'), ('None', _HINT)])
def test_the_error_may_stand_in_a_case(details: str, output: str, local_dg: DeepGym) -> None:
    result = local_dg.run(_env(_CASE.replace('DETAILS', details)), _FENCED)

    assert (result.output, result.score, result.error_type) == (output, 0.0, None)


@needs_sandbox
@pytest.mark.parametrize(
    'answer',
    [
        _TWICE,
        'def twice(n):\n    return 3 * n\n',
        'def twice(n):\n    return 2 *\n',  # nothing to take out
        f'Here is it:\n{_TWICE}',
        # Python as it is, whose own error is the one to see
        f'"""Doubles.\n\n{_FENCED}\n"""\nimport json\n\n\ndef twice(n):\n    json.loads("")\n',
    ],
)
def test_no_other_answer_gets_that_hint(answer: str, local_dg: DeepGym) -> None:
    assert _HINT not in local_dg.run(_env(), answer).output


@needs_sandbox
def test_a_pass_keeps_its_output(local_dg: DeepGym) -> None:
    verdict = '{"score": 1.0, "passed": True, "details": "it names the SyntaxError"}'
    env = _env(f'def verify(path):\n    return {verdict}\n')

    assert local_dg.run(env, _FENCED).output == 'it names the SyntaxError'


@needs_sandbox
async def test_the_async_client_names_it_too(monkeypatch: pytest.MonkeyPatch) -> None:
    dg = AsyncDeepGym(mode='local')
    assert (await dg.run(_env(), _FENCED)).output.endswith(f'\n{_HINT}')

    judged = VerifierResult(score=0.0, passed=False, details='SyntaxError: invalid syntax')
    monkeypatch.setattr(dg, '_local_executor', None)
    monkeypatch.setattr(dg, '_daytona', SimpleNamespace())
    monkeypatch.setattr(dg, '_create_sandbox', AsyncMock())
    monkeypatch.setattr(dg, '_cleanup_sandbox', AsyncMock())
    monkeypatch.setattr(dg, '_run_judge', AsyncMock(return_value=ExecutionResult(judged, '', 1)))
    assert (await dg.run(_env(), _FENCED)).output == f'SyntaxError: invalid syntax\n{_HINT}'
