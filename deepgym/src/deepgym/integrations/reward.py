"""Universal reward function interface for RL training frameworks.

DeepGym produces reward signals (score 0.0-1.0) that plug into any RL algorithm:
GRPO, DAPO, PPO, RLOO, REINFORCE++, Dr.GRPO, MaxRL, ScaleRL, etc.

The training framework handles advantage computation, clipping, and loss aggregation.
DeepGym handles execution, verification, and scoring.

The reward functions here and in the TRL, Axolotl and DAPO adapters share two rules:

- What runs is the code :func:`~deepgym.integrations.verl.extract_code` picks from the
  completion's last assistant turn (:func:`solutions`).
- A completion that got no verdict (the sandbox or verifier failed, see
  ``RunResult.has_verdict``) is rewarded None, not 0.0. Leave it out of the loss and out
  of its group's baseline; TRL 1.6+ does both when every reward function returns None
  for a completion. Too many of those in a row log a warning (:class:`MaskedRate`).
"""

from __future__ import annotations

import logging
import math
import threading
from collections.abc import Mapping, Sequence

from deepgym.async_core import AsyncDeepGym
from deepgym.benchmark_envs import route_batch
from deepgym.call_slips import refuse_one_text
from deepgym.case_text import alike, written_out
from deepgym.core import DeepGym
from deepgym.integrations.verl import extract_code
from deepgym.models import BatchResult, Environment, RunResult, of_harbor
from deepgym.passk import hypergeometric_pmf
from deepgym.qa.evidence import why_unscored
from deepgym.traces.redacted import redact_error

logger = logging.getLogger(__name__)

Completion = str | Sequence[Mapping[str, object]]
"""One completion: decoded text, or a conversation of message dicts (as TRL passes them)."""

MASKED_WARN_RATE = 0.05
"""Share of a batch kept out of training (no verdict) above which :class:`MaskedRate` warns."""

MASKED_BATCH = 100
"""Samples in a batch for that warning: trainers hand samples over one at a time."""

_LENGTH_ALPHA = 0.05
"""Per-block significance level for the one-sided test of concentration among long samples."""

_ERROR_CHARS = 500
"""Characters of the error in that warning: DeepGym's own are shorter, a provider can send a page. A
longer one ends in three dots."""


class MaskedRate:
    """Warn about missing verdicts across a block and among its longest answers.

    Only failures that aren't the policy's doing are masked (see
    :func:`~deepgym.exceptions.is_infrastructure_failure`), so a masked rate that climbs
    means a provider outage, or a policy that found a way to get its failures masked and
    escape their penalty. So it names the most frequent error. Each block holds ``MASKED_BATCH``
    consecutive samples.
    """

    def __init__(self, source: str) -> None:
        self._source = source
        self._lock = threading.Lock()
        self._masked = self._total = 0
        self._block: list[tuple[int | None, bool, str]] = []

    def record(self, *, masked: bool, length: int | None = None, why: str = '') -> None:
        """Report each block, warning on a high overall rate or excess masking in its long tail.
        *why* is the error of a masked sample (see :func:`~deepgym.qa.evidence.why_unscored`)."""
        with self._lock:
            self._masked += masked
            self._total += 1
            self._block.append((length, masked, why))
            if len(self._block) < MASKED_BATCH:
                return
            block, self._block = self._block, []
            run_masked, run_total = self._masked, self._total
        batch_masked = sum(mask for _, mask, _ in block)
        known = sorted((size, mask) for size, mask, _ in block if size is not None)
        tail = 'longest quarter unavailable'
        enriched = False
        if known:
            cutoff = known[3 * len(known) // 4][0]
            longest = [mask for size, mask in known if size >= cutoff]
            tail_masked = sum(longest)
            # Condition on the observed number of outages among samples we can rank.
            low, pmf = hypergeometric_pmf(len(known), sum(mask for _, mask in known), len(longest))
            p_value = math.fsum(pmf[tail_masked - low :])
            enriched = (
                tail_masked / len(longest) > batch_masked / len(block) and p_value <= _LENGTH_ALPHA
            )
            tail = (
                f'{tail_masked} of {len(longest)} in the longest quarter '
                f'({tail_masked / len(longest):.1%}, including ties, one-sided p={p_value:.3g})'
            )
        high_overall = batch_masked > MASKED_WARN_RATE * len(block)
        logger.log(
            logging.WARNING if high_overall or enriched else logging.INFO,
            '%s: %d of the last %d samples got no verdict and were kept out of training '
            '(%d of %d this run).%s %s, %d lengths unknown.%s%s',
            self._source,
            batch_masked,
            len(block),
            run_masked,
            run_total,
            _errors([why for _, mask, why in block if mask and why], batch_masked),
            tail,
            len(block) - len(known),
            ' Overall masked rate exceeds 5%.' if high_overall else '',
            ' Masked runs concentrate among longer samples.' if enriched else '',
        )

    def record_batch(
        self, batch: BatchResult, completions: Sequence[Completion] | None = None
    ) -> None:
        """Count every run in *batch*, masked if it got no verdict."""
        if completions is not None and len(completions) != len(batch.results):
            raise ValueError('Expected one completion per batch result')
        for i, result in enumerate(batch.results):
            length = len(_answer_text(completions[i])) if completions is not None else None
            why = '' if result.has_verdict else why_unscored(result)
            self.record(masked=not result.has_verdict, length=length, why=why)


def _errors(whys: Sequence[str], masked: int) -> str:
    """The most frequent of the errors in *whys*, which cost *masked* samples their verdict, and how
    many others there were."""
    if not whys:
        return ''
    most, *others = sorted(alike(whys), key=len, reverse=True)
    error = written_out(redact_error(most[0])).removesuffix('.')
    if len(error) > _ERROR_CHARS:
        error = f'{error[:_ERROR_CHARS]}...'
    where = f'Error in all {masked}'
    if len(most) < masked:
        where = f'Most frequent error, in {len(most)} of the {masked}'
    example = ', for example' if len(set(most)) > 1 else ''
    count = '1 other error' if len(others) == 1 else f'{len(others)} other errors'
    more = f' {count}, in {sum(map(len, others))} of the {masked}.' if others else ''
    return f' {where}{example}: "{error}".{more}'


def _answer_text(completion: Completion) -> str:
    """Return the last assistant turn's text; content given as parts has its text parts joined."""
    if isinstance(completion, str):
        return completion
    turns = [message for message in completion if message.get('role') == 'assistant']
    content = turns[-1].get('content') if turns else None
    if isinstance(content, str):
        return content
    return ''.join(part['text'] for part in content or () if part.get('type') == 'text')


def solutions(
    completions: Sequence[Completion], env: Environment, /, **kwargs: object
) -> list[str]:
    """Return the code to run for each completion, graded with *env*.

    For a MixedEnvironment, that is with the child environment each completion's share of
    *kwargs*, the batch's run kwargs, routes it to (:func:`~deepgym.benchmark_envs.route_batch`).

    Raises:
        TypeError: If *completions* is one text in place of a list.
    """
    refuse_one_text(completions)
    children = route_batch(env, len(completions), kwargs)
    return [
        extract_code(_answer_text(completion), child)
        for completion, child in zip(completions, children, strict=True)
    ]


def reward(result: RunResult, component: str | None = None) -> float | None:
    """Return *result*'s score, or its reward *component* if it has one; None without a verdict."""
    if not result.has_verdict:
        return None
    if component is None:
        return result.score
    return (result.reward_components or {}).get(component, result.score)


def _shaped(result: RunResult) -> dict[str, float] | None:
    """Return *result*'s reward components (or its score); None without a verdict."""
    if not result.has_verdict:
        return None
    return result.reward_components or {'score': result.score}


def _per_test(result: RunResult) -> dict[str, float] | None:
    """Return *result*'s per-case scores plus 'overall'; None without a verdict. A Harbor run has
    'overall' alone: its cases are a report that the answer's code could have written."""
    if not result.has_verdict:
        return None
    cases = () if of_harbor(result) else result.cases or ()
    rewards = {c.id or f'case_{i}': c.score for i, c in enumerate(cases)}
    rewards['overall'] = result.score
    return rewards


class RewardFunction:
    """Drop-in reward function for any RL training framework.

    Usage:
        reward_fn = RewardFunction(env=env, max_parallel=100)
        scores = reward_fn(model_outputs)  # list[float | None]
    """

    def __init__(
        self,
        env: Environment,
        dg: DeepGym | None = None,
        max_parallel: int = 10,
    ) -> None:
        self._env = env
        self._dg = dg or DeepGym(mode='auto')
        self._max_parallel = max_parallel
        self._masked = MaskedRate('RewardFunction')

    def __call__(self, outputs: Sequence[Completion], **kwargs: object) -> list[float | None]:
        """Score a batch of model outputs: a score in [0, 1] each, None without a verdict."""
        return [reward(r) for r in self.call_with_details(outputs, **kwargs).results]

    def call_with_details(self, outputs: Sequence[Completion], **kwargs: object) -> BatchResult:
        """Score with full details (reward_components, metrics, has_verdict, etc.)."""
        batch = self._dg.run_batch(
            self._env,
            solutions(outputs, self._env, **kwargs),
            max_parallel=self._max_parallel,
            **kwargs,
        )
        self._masked.record_batch(batch, outputs)
        return batch

    def shaped_rewards(
        self, outputs: Sequence[Completion], **kwargs: object
    ) -> list[dict[str, float] | None]:
        """Return shaped reward components for each output; None without a verdict.

        Useful for GRPO/DAPO which benefit from multi-dimensional rewards:
        e.g. {"correctness": 0.8, "efficiency": 0.9, "style": 0.7}
        """
        return [_shaped(r) for r in self.call_with_details(outputs, **kwargs).results]

    def per_test_rewards(
        self, outputs: Sequence[Completion], **kwargs: object
    ) -> list[dict[str, float] | None]:
        """Return per-test-case score breakdown for each output.

        Each dict maps test case IDs to their individual scores plus an
        'overall' key with the aggregate score. When verifiers emit a
        ``cases`` list, this enables fine-grained reward shaping for GRPO
        training where individual test outcomes inform the reward signal.

        Args:
            outputs: Model completions (text or conversations).

        Returns:
            List of dicts, one per output. Each dict contains per-test scores
            like ``{'test_0': 1.0, 'test_1': 0.0, 'overall': 0.5}``.
            Falls back to ``{'overall': <score>}`` when no per-test cases
            are available and for a Harbor task, whose cases are only a report,
            and is None for an output that got no verdict.
        """
        return [_per_test(r) for r in self.call_with_details(outputs, **kwargs).results]


class AsyncRewardFunction:
    """Async version of RewardFunction for frameworks using asyncio."""

    def __init__(
        self,
        env: Environment,
        dg: AsyncDeepGym | None = None,
        max_parallel: int = 10,
    ) -> None:
        self._env = env
        self._dg = dg or AsyncDeepGym(mode='auto')
        self._max_parallel = max_parallel
        self._masked = MaskedRate('AsyncRewardFunction')

    async def __call__(self, outputs: Sequence[Completion]) -> list[float | None]:
        """Score a batch of model outputs: a score in [0, 1] each, None without a verdict."""
        return [reward(r) for r in (await self.call_with_details(outputs)).results]

    async def call_with_details(self, outputs: Sequence[Completion]) -> BatchResult:
        """Score with full details (reward_components, metrics, has_verdict, etc.)."""
        batch = await self._dg.run_batch(
            self._env, solutions(outputs, self._env), max_parallel=self._max_parallel
        )
        self._masked.record_batch(batch, outputs)
        return batch

    async def shaped_rewards(self, outputs: Sequence[Completion]) -> list[dict[str, float] | None]:
        """Return shaped reward components for each output; None without a verdict."""
        return [_shaped(r) for r in (await self.call_with_details(outputs)).results]

    async def per_test_rewards(
        self, outputs: Sequence[Completion]
    ) -> list[dict[str, float] | None]:
        """Return per-test-case score breakdown for each output.

        Async version of :meth:`RewardFunction.per_test_rewards`. Each dict
        maps test case IDs to their individual scores plus an 'overall' key.

        Args:
            outputs: Model completions (text or conversations).

        Returns:
            List of dicts, one per output, with per-test scores and 'overall';
            None for an output that got no verdict.
        """
        return [_per_test(r) for r in (await self.call_with_details(outputs)).results]
