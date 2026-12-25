"""TRL (HuggingFace) GRPOTrainer integration.

TRL's GRPOTrainer accepts reward functions via the reward_funcs parameter.
Reward functions receive keyword arguments and return one reward per completion.

Completions arrive as plain strings (standard datasets) or as lists of messages
(conversational datasets, with tool results and several assistant turns when the
model calls tools). Either way the last assistant turn is the answer, and the code
:func:`~deepgym.integrations.verl.extract_code` picks from it is what runs, as in the verl
adapter.

A completion that got no verdict (the sandbox or verifier failed) is rewarded None
instead of 0.0. TRL 1.6+ leaves a completion that every reward function scored None
out of its group's baseline and gives it zero advantage, so a failed sandbox neither
penalizes the completion nor shifts its siblings' advantages. (Older TRL treats the
None as 0.0.) Too many completions without a verdict log a warning
(:class:`~deepgym.integrations.reward.MaskedRate`), and so do too many prompts whose
completions all earned one reward (:class:`~deepgym.integrations.spread.SpreadWatch`).

Supported signatures (from TRL docs):
    def reward_func(completions, **kwargs) -> list[float]
    def reward_func(completions, prompts, **kwargs) -> list[float]
    def reward_func(completions, ground_truth, **kwargs) -> list[float]
    async def reward_func(completions, **kwargs) -> list[float]

Usage:
    from deepgym.integrations.trl import make_trl_reward_fn

    reward_fn = make_trl_reward_fn(env=env)

    trainer = GRPOTrainer(
        model='Qwen/Qwen2-0.5B-Instruct',
        reward_funcs=[reward_fn],
        train_dataset=dataset,
    )

Sources:
    - https://huggingface.co/docs/trl/main/en/grpo_trainer
    - https://github.com/huggingface/trl (trl/trainer/grpo_trainer.py: _calculate_rewards,
      and the unscorable-completion mask in _generate_and_score_completions)
"""

from __future__ import annotations

import asyncio
import statistics
from collections.abc import Awaitable, Callable, Sequence
from weakref import WeakKeyDictionary

from deepgym.core import DeepGym
from deepgym.integrations.reward import Completion, MaskedRate, _answer_text, reward, solutions
from deepgym.integrations.spread import SpreadWatch
from deepgym.models import BatchResult, Environment

# Shared by every TRL reward function, and Axolotl's row_reward_fn.
_MASKED = MaskedRate('TRL reward function')
# One for each trainer whose only reward function is DeepGym's (see chart).
_WATCHES: WeakKeyDictionary[object, SpreadWatch] = WeakKeyDictionary()


def grade(
    env: Environment,
    dg: DeepGym,
    completions: Sequence[Completion],
    max_parallel: int = 32,
    /,
    **kwargs: object,
) -> BatchResult:
    """Run the code of each completion in *env* and count the ones that got no verdict."""
    batch = dg.run_batch(
        env,
        solutions(completions, env, **kwargs),
        max_parallel=min(len(completions), max_parallel),
        **kwargs,
    )
    _MASKED.record_batch(batch, completions)
    return batch


def chart(
    reward_fn: Callable,
    batch: BatchResult,
    completions: Sequence[Completion],
    rewards: Sequence[float | None],
    log_metric: Callable[[str, float], None] | None,
) -> None:
    """Log what a batch earned to the trainer that was given *reward_fn*.

    *log_metric* is that trainer's method. A call by a function of the user's around *reward_fn*
    logs nothing: it may hold a part of the batch, or come from some of the processes only, and
    TRL 1.13 and older hang on a metric that not every process logs.
    """
    trainer = getattr(log_metric, '__self__', None)
    try:
        given, size = trainer.reward_funcs, trainer.num_generations
        training, accelerator = trainer.model.training, trainer.accelerator
        process, processes = accelerator.process_index, accelerator.num_processes
    except AttributeError:  # no trainer, or none like TRL's
        return
    if not completions or all(function is not reward_fn for function in given):
        return
    log_metric('deepgym/pass_rate', batch.passed / batch.total)
    log_metric('deepgym/no_verdict', batch.no_verdict_count / batch.total)
    if len(given) > 1 or not training:
        return  # the policy learns from the sum of its reward functions, and only in training
    # TRL lines up the completions of all processes and cuts the line into prompts of *size*.
    count = len(completions)
    skips = [-index * count % size for index in range(processes)]
    watch = _WATCHES.setdefault(trainer, SpreadWatch('TRL reward function'))
    texts = [_answer_text(completion) for completion in completions]
    taught_nothing = [
        watch.record(rewards[start : start + size], texts[start : start + size])
        for start in range(skips[process], count - size + 1, size)
    ]
    if all(count - skip >= size for skip in skips):  # each process has a whole prompt to log for
        log_metric('deepgym/no_spread', statistics.fmean(taught_nothing))


def _scorer(
    env: Environment, dg: DeepGym | None, max_parallel: int, component: str | None = None
) -> Callable[[Callable, Sequence[Completion], dict[str, object]], list[float | None]]:
    """Return the body of a reward function; its first argument is the function TRL is given."""
    _dg = dg or DeepGym(mode='auto')

    def score(
        reward_fn: Callable, completions: Sequence[Completion], kwargs: dict[str, object]
    ) -> list[float | None]:
        if not completions:
            return []
        batch = grade(env, _dg, completions, max_parallel, **kwargs)
        rewards = [reward(result, component) for result in batch.results]
        chart(reward_fn, batch, completions, rewards, kwargs.get('log_metric'))
        return rewards

    return score


def make_trl_reward_fn(
    env: Environment,
    dg: DeepGym | None = None,
    max_parallel: int = 32,
    component: str | None = None,
) -> Callable[..., list[float | None]]:
    """Create a sync reward function compatible with TRL's GRPOTrainer.

    TRL calls: reward_func(completions=..., prompts=..., **kwargs)
    where completions are decoded strings or conversations (lists of message dicts).

    Args:
        env: DeepGym environment with verifier.
        dg: Optional DeepGym client (auto-created if None).
        max_parallel: Most sandbox runs at once.
        component: Reward component to return instead of the score (a result without
            it falls back to its score), for one reward function per component.

    Returns:
        Callable matching TRL's reward_funcs interface: a score between 0.0 and 1.0
        per completion, or None for one that got no verdict. It also logs metrics to the
        trainer it is given to (:func:`chart`).
    """
    score = _scorer(env, dg, max_parallel, component)

    def reward_fn(completions: Sequence[Completion], **kwargs: object) -> list[float | None]:
        """Score completions against the DeepGym environment.

        Args:
            completions: Decoded strings or conversations, one per sample.
            **kwargs: Additional TRL args (prompts, ground_truth, etc.)

        Returns:
            One score between 0.0 and 1.0 per completion; None where there was no verdict.
        """
        return score(reward_fn, completions, kwargs)

    return reward_fn


def make_trl_async_reward_fn(
    env: Environment,
    dg: DeepGym | None = None,
    max_parallel: int = 32,
) -> Callable[..., Awaitable[list[float | None]]]:
    """Create an async reward function for TRL's GRPOTrainer.

    Async reward functions run concurrently when multiple are provided,
    reducing latency for I/O-bound verification (e.g., Daytona sandboxes).

    Args:
        env: DeepGym environment with verifier.
        dg: Optional DeepGym client (auto-created if None).
        max_parallel: Most sandbox runs at once.

    Returns:
        Async callable matching TRL's reward_funcs interface, scoring as
        :func:`make_trl_reward_fn` does.
    """
    score = _scorer(env, dg, max_parallel)

    async def reward_fn(completions: Sequence[Completion], **kwargs: object) -> list[float | None]:
        """Score completions in a worker thread; see :func:`make_trl_reward_fn`."""
        return await asyncio.to_thread(score, reward_fn, completions, kwargs)

    return reward_fn
