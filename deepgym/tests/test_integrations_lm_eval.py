"""Tests for deepgym.integrations.lm_eval against the real lm-evaluation-harness.

The tasks run through ``lm_eval.simple_evaluate`` with a scripted model, so lm-eval
builds the requests (including the ``metadata`` keyword it passes to
``construct_requests``), calls ``process_results`` and aggregates the metrics itself.
"""

from __future__ import annotations

import math
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import pytest

from deepgym.core import DeepGym
from deepgym.integrations.lm_eval import make_lm_eval_task
from deepgym.models import Environment

REVERSE_DIR = Path(__file__).resolve().parent.parent / 'src' / 'deepgym' / 'envs' / 'reverse_string'
GOOD_SOLUTION = 'def reverse_string(s: str) -> str:\n    return s[::-1]\n'


@pytest.fixture()
def env() -> Environment:
    """Return reverse_string environment for lm-eval tests."""
    return Environment(
        task=(REVERSE_DIR / 'task.md').read_text(encoding='utf-8'),
        verifier_path=REVERSE_DIR / 'verifier.py',
    )


@pytest.fixture()
def lm_eval() -> ModuleType:
    """The installed lm_eval package; the test is skipped without it."""
    return pytest.importorskip('lm_eval')


def test_raises_import_error_when_lm_eval_missing(env: Environment) -> None:
    with patch('builtins.__import__', side_effect=ImportError('no lm_eval')):
        with pytest.raises(ImportError, match='lm-evaluation-harness'):
            make_lm_eval_task(env, task_name='reverse_string', max_gen_toks=8192)


def _evaluate(
    lm_eval: ModuleType, reply: str, *tasks: object, gen_kwargs: dict | None = None
) -> tuple[dict, list]:
    """Run *tasks* through lm_eval.simple_evaluate with a model that always says *reply*."""
    from lm_eval.api.model import LM
    from lm_eval.tasks import TaskManager

    class Scripted(LM):
        def __init__(self) -> None:
            super().__init__()
            self.requests: list = []

        def generate_until(self, requests: list, disable_tqdm: bool = False) -> list[str]:
            self.requests.extend(requests)
            return [reply] * len(requests)

        def loglikelihood(self, requests: list, disable_tqdm: bool = False) -> list:
            raise NotImplementedError

        def loglikelihood_rolling(self, requests: list, disable_tqdm: bool = False) -> list:
            raise NotImplementedError

    model = Scripted()
    # Our tasks are objects; skip indexing lm-eval's thousands of built-in task configs.
    task_manager = TaskManager(include_defaults=False)
    out = lm_eval.simple_evaluate(
        model=model,
        tasks=list(tasks),
        task_manager=task_manager,
        bootstrap_iters=0,
        gen_kwargs=gen_kwargs,
    )
    return out['results'], model.requests


def test_fenced_answer_is_scored_by_the_verifier(
    lm_eval: ModuleType, env: Environment, local_dg: DeepGym
) -> None:
    """The task builds, lm-eval queries the model, and the fenced code inside is what runs."""
    results, requests = _evaluate(
        lm_eval,
        f'Sure:\n```python\n{GOOD_SOLUTION}```',
        make_lm_eval_task(env, 'reverse_string', local_dg, max_gen_toks=8192),
    )

    metrics = results['deepgym_reverse_string']
    assert metrics['deepgym_score,none'] == 1.0
    assert metrics['deepgym_pass,none'] == 1.0
    assert metrics['deepgym_verdict,none'] == 1.0
    prompt, generation_kwargs = requests[0].args
    assert prompt == env.task
    # No stop strings: code has blank lines, so only EOS or max_gen_toks may end it.
    assert generation_kwargs['until'] == []


def test_generation_runs_to_the_maximum_the_caller_states(
    lm_eval: ModuleType, env: Environment, local_dg: DeepGym
) -> None:
    """No length of ours or lm-eval's 256 default: the model's maximum, stated by the
    caller, reaches the model, and there is no default to fall back on."""
    task = make_lm_eval_task(env, 'r', local_dg, max_gen_toks=32768)

    _, requests = _evaluate(lm_eval, GOOD_SOLUTION, task)

    assert requests[0].args[1]['max_gen_toks'] == 32768
    with pytest.raises(TypeError, match='max_gen_toks'):
        make_lm_eval_task(env, 'r', local_dg)  # type: ignore[call-arg]


def test_a_verifier_failure_is_not_a_wrong_answer(
    lm_eval: ModuleType, env: Environment, local_dg: DeepGym
) -> None:
    broken = Environment(task='t', verifier_code='raise SystemExit(3)\n', verifier_mode='script')

    results, _ = _evaluate(
        lm_eval,
        GOOD_SOLUTION,
        make_lm_eval_task(env, 'reverse_string', local_dg, max_gen_toks=8192),
        make_lm_eval_task(broken, 'broken', local_dg, max_gen_toks=8192),
    )

    assert results['deepgym_reverse_string']['deepgym_score,none'] == 1.0
    failed = results['deepgym_broken']
    assert math.isnan(failed['deepgym_score,none'])
    assert math.isnan(failed['deepgym_pass,none'])
    assert failed['deepgym_verdict,none'] == 0.0


def test_a_wrong_answer_scores_zero_with_a_verdict(
    lm_eval: ModuleType, env: Environment, local_dg: DeepGym
) -> None:
    results, _ = _evaluate(
        lm_eval, 'pass\n', make_lm_eval_task(env, 'reverse_string', local_dg, max_gen_toks=8192)
    )

    metrics = results['deepgym_reverse_string']
    assert metrics['deepgym_score,none'] == 0.0
    assert metrics['deepgym_pass,none'] == 0.0
    assert metrics['deepgym_verdict,none'] == 1.0


def test_tests_after_the_answer_are_not_what_runs(
    lm_eval: ModuleType, env: Environment, local_dg: DeepGym
) -> None:
    """The solution, then a block of asserts that call it: the solution is graded."""
    reply = f"```python\n{GOOD_SOLUTION}```\n```python\nassert reverse_string('ab') == 'ba'\n```"
    results, _ = _evaluate(
        lm_eval, reply, make_lm_eval_task(env, 'reverse_string', local_dg, max_gen_toks=8192)
    )

    assert results['deepgym_reverse_string']['deepgym_score,none'] == 1.0
