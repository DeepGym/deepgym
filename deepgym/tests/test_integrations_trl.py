"""DeepGym's TRL reward function inside a real GRPOTrainer step (needs trl>=1.6 and torch).

A scripted rollout gives one prompt four conversational completions: two right, one
wrong and one the verifier crashes on. TRL must train on a real 0 for the wrong one and
leave the crash out: no advantage for it, and no say in its siblings' baseline.

TRL 1.15 computes log-probs with Triton kernels, so its GRPO step needs Linux and a GPU;
on CPU this runs with TRL 1.14, whose reward and advantage code is the same.
"""

from __future__ import annotations

import math
from itertools import cycle
from pathlib import Path

import pytest

from deepgym.core import DeepGym
from deepgym.integrations.trl import make_trl_reward_fn
from deepgym.models import Environment

trl = pytest.importorskip('trl')
datasets = pytest.importorskip('datasets')

TINY_MODEL = 'trl-internal-testing/tiny-Qwen2ForCausalLM-2.5'
ANSWERS = ['right', 'right', 'wrong', 'boom']

MIXED = Environment(
    task='Say right.',
    verifier_code=(
        'source = open(solution_path).read()\n'
        "if 'boom' in source:  # a crash after reading the answer would be the answer's 0\n"
        "    return {'score': 0.0, 'passed': False, 'error_type': 'runtime_error'}\n"
        "return 1.0 if 'right' in source else 0.0\n"
    ),
)
"""Judges 'right' 1.0 and 'wrong' 0.0, and reports its own error on 'boom': no verdict."""


def _scripted_rollout(prompts: list, trainer: object) -> dict:
    """Answer the (repeated) prompt with ANSWERS in order, as tokens of the trainer's model."""
    tokenizer = trainer.processing_class  # type: ignore[attr-defined]
    answers = cycle(ANSWERS)
    texts = [
        tokenizer.apply_chat_template(p, add_generation_prompt=True, tokenize=False)
        for p in prompts
    ]
    prompt_ids = [tokenizer(text, add_special_tokens=False)['input_ids'] for text in texts]
    completion_ids = [
        tokenizer.encode(next(answers), add_special_tokens=False) + [tokenizer.eos_token_id]
        for _ in prompts
    ]
    logprobs = [[0.0] * len(ids) for ids in completion_ids]
    return {'prompt_ids': prompt_ids, 'completion_ids': completion_ids, 'logprobs': logprobs}


def _train_one_step(
    output_dir: Path, dg: DeepGym, questions: list[str], **config: object
) -> trl.GRPOTrainer:
    """Return the trainer after one GRPO step on ANSWERS, with *questions* as its dataset."""
    reward_fn = make_trl_reward_fn(MIXED, dg)
    dataset = datasets.Dataset.from_list(
        [{'prompt': [{'role': 'user', 'content': question}]} for question in questions]
    )
    args = trl.GRPOConfig(
        output_dir=str(output_dir),
        per_device_train_batch_size=len(ANSWERS),
        max_completion_length=8,
        max_steps=1,
        report_to='none',
        use_cpu=True,
        **config,
    )
    trainer = trl.GRPOTrainer(
        model=TINY_MODEL,
        reward_funcs=[reward_fn],
        args=args,
        train_dataset=dataset,
        eval_dataset=dataset,
        rollout_func=_scripted_rollout,
    )
    trainer.train()
    return trainer


REPEATED = ['Say right.'] * len(ANSWERS)
"""The dataset of the docs' quick-start: one task in every row."""


def test_grpo_trains_on_a_real_zero_and_leaves_a_crash_out(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    trainer = _train_one_step(tmp_path, local_dg, REPEATED, num_generations=len(ANSWERS))

    rewards = list(trainer._logs['rewards']['reward_fn'])
    advantages = list(trainer._logs['advantages'])
    assert rewards[:3] == [1.0, 1.0, 0.0]
    assert math.isnan(rewards[3])
    # The baseline is the mean and std of [1, 1, 0]; the unjudged answer gets no advantage.
    mean, std = 2 / 3, math.sqrt(1 / 3)
    expected = [(1 - mean) / (std + 1e-4)] * 2 + [(0 - mean) / (std + 1e-4), 0.0]
    assert advantages == pytest.approx(expected, abs=1e-4)


@pytest.mark.parametrize(
    'questions', [REPEATED, [f'Say right, {i}.' for i in range(4)]], ids=['repeated', 'distinct']
)
def test_the_trainer_charts_what_its_own_metric_misses(
    tmp_path: Path, local_dg: DeepGym, questions: list[str]
) -> None:
    """One prompt gets two right answers, the other a wrong one and a crash: neither teaches.

    With scale_rewards='batch', TRL's metric only asks whether the whole batch earned one reward.
    """
    trainer = _train_one_step(
        tmp_path, local_dg, questions, num_generations=2, scale_rewards='batch'
    )
    trained = trainer.state.log_history[-1]
    evaluated = trainer.evaluate()

    assert trained['frac_reward_zero_std'] == 0.0
    assert trained['deepgym/no_spread'] == 1.0
    assert (trained['deepgym/pass_rate'], trained['deepgym/no_verdict']) == (0.5, 0.25)
    assert evaluated['eval_deepgym/pass_rate'] == 0.5
    assert 'eval_deepgym/no_spread' not in evaluated


def test_trls_metric_is_one_when_a_whole_batch_earns_the_same(
    tmp_path: Path, local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What the docs say of scale_rewards='batch'."""
    monkeypatch.setitem(globals(), 'ANSWERS', ['wrong'] * 4)

    trainer = _train_one_step(
        tmp_path, local_dg, REPEATED, num_generations=2, scale_rewards='batch'
    )

    assert trainer.state.log_history[-1]['frac_reward_zero_std'] == 1.0
