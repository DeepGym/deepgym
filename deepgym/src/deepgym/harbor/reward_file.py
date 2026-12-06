"""Read the reward a Harbor task's tests/test.sh leaves in its reward folder.

Reward precedence follows Harbor: reward.json wins over reward.txt.
"""

from __future__ import annotations

import shlex
import statistics

from deepgym.exceptions import VerifierError
from deepgym.json_reading import read_json
from deepgym.models import SCORE_TOLERANCE, VerifierResult, checked_score
from deepgym.sandboxes import ExecResult


def read_reward_command(directory: str) -> str:
    """Shell that prints the reward file's name, then its contents; ``none`` if missing.

    reward.json wins over reward.txt, as in Harbor (see the module docstring).
    """
    folder = shlex.quote(directory)
    return (
        f'for name in reward.json reward.txt; do if [ -f {folder}/"$name" ]; then '
        f'echo "$name"; cat {folder}/"$name"; exit $?; fi; done; echo none'
    )


def reward_result(listing: str, tests: ExecResult) -> VerifierResult:
    """Turn the output of :func:`read_reward_command` into a verifier result.

    reward.txt holds one number. reward.json maps labels to numbers: its ``reward`` is
    the score if present, else the mean of all of them, and each becomes a reward component.

    Raises:
        InvalidScoreError: If the score isn't a finite number in [0, 1].
        VerifierError: If tests/test.sh wrote no reward, or an unreadable one.
    """
    name, _, body = listing.partition('\n')
    components: dict[str, float] | None = None
    try:
        if name == 'reward.txt':
            score = float(body)
        elif name == 'reward.json':
            components = {str(key): float(value) for key, value in read_json(body).items()}
            score = (
                components['reward']
                if 'reward' in components
                else statistics.fmean(components.values())
            )
        else:
            raise VerifierError(
                f'tests/test.sh wrote no reward (exit {tests.exit_code}): {tests.output}'
            )
    # OverflowError: a whole number too large for a float, or a mean of values that overflows.
    except (ValueError, TypeError, AttributeError, OverflowError) as exc:
        raise VerifierError(f'Unreadable {name}: {body!r}') from exc
    score = checked_score(score)
    return VerifierResult(
        score=score,
        passed=score >= 1 - SCORE_TOLERANCE,
        details=f'{name}: {score:g} (tests/test.sh exit {tests.exit_code})',
        reward_components=components,
        metrics={'tests_exit_code': tests.exit_code},
    )
