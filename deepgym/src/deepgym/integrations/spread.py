"""Watch whether a policy still learns from the rewards it is given.

A group-relative trainer (GRPO, DAPO, RLOO) learns from the differences between the rewards of
one prompt's answers. A prompt whose answers all earn the same teaches it nothing, and a steady
mean reward doesn't show that.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Sequence

from deepgym.models import SCORE_TOLERANCE

logger = logging.getLogger(__name__)

SPREAD_BLOCK = 100
"""Prompts in each of :class:`SpreadWatch`'s reports."""

NO_SPREAD_WARN = 80
"""Prompts of a block that taught nothing from which it is a warning. At 8 answers a prompt, a
policy that solves 1 answer in 40 is about there."""

_REPEATED = 'one answer was repeated'
_NOTHING = 'no answer earned anything'
_FULL = 'every answer earned full marks'
_KEEP = 'train on tasks it solves some of the time (see deepgym screen --keep).'
_ADVICE = {
    _REPEATED: 'The policy is settling on one answer per prompt: go back to an earlier '
    'checkpoint and lower the learning rate, add a KL penalty or sample at a higher temperature.',
    _NOTHING: f'The tasks are too hard for this policy: {_KEEP}',
    _FULL: f'The tasks are too easy for this policy: {_KEEP}',
}


def _taught_nothing(rewards: Sequence[float | None], texts: Sequence[str]) -> str | None:
    """Why a prompt's answers taught nothing; None if two of them earned different rewards."""
    earned = [reward for reward in rewards if reward is not None]
    if len(earned) < 2:
        return 'fewer than two answers got a verdict'
    if max(earned) - min(earned) > SCORE_TOLERANCE:
        return None
    if len(set(texts)) == 1:
        return _REPEATED
    if max(earned) <= SCORE_TOLERANCE:
        return _NOTHING
    return _FULL if min(earned) >= 1 - SCORE_TOLERANCE else 'all earned the same partial reward'


class SpreadWatch:
    """Log how many of every ``SPREAD_BLOCK`` prompts taught nothing, and why; warn when most did.

    Keep one per run: a second run, or evaluation prompts, would hide or fake a stalled one.
    """

    def __init__(self, source: str) -> None:
        self._source = source
        self._reasons: list[str | None] = []

    def record(self, rewards: Sequence[float | None], texts: Sequence[str]) -> bool:
        """Count one prompt by its answers' *rewards* (None without a verdict) and *texts*.

        Returns:
            Whether the prompt taught nothing.
        """
        reason = _taught_nothing(rewards, texts)
        self._reasons.append(reason)
        if len(self._reasons) == SPREAD_BLOCK:
            self._report()
        return reason is not None

    def _report(self) -> None:
        """Log the finished block and start the next."""
        reasons, self._reasons = Counter(filter(None, self._reasons)), []
        text = f'{reasons.total()} of the last {SPREAD_BLOCK} prompts taught nothing'
        if reasons:
            why = ', '.join(f'in {count} {reason}' for reason, count in reasons.most_common())
            text += f' (no two answers earned different rewards): {why}'
        if reasons.total() < NO_SPREAD_WARN:
            logger.info('%s: %s.', self._source, text)
            return
        advice = _ADVICE.get(reasons.most_common(1)[0][0], '')
        logger.warning(
            '%s: %s. Training has almost stopped learning. %s', self._source, text, advice
        )
