"""Read the reward a Harbor task's tests/test.sh leaves in its reward folder.

Reward precedence follows Harbor: reward.json wins over reward.txt.
"""

from __future__ import annotations

import shlex
import statistics

from deepgym.exceptions import VerifierError
from deepgym.json_reading import read_json, whole_json, whole_text
from deepgym.models import SCORE_TOLERANCE, VerifierResult, checked_score
from deepgym.sandboxes import ExecResult

# From here on a mean names how many numbers it is of, not which.
_NAMED = 10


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
    The details say when the score is a mean, and of what.

    Raises:
        InvalidScoreError: If the score isn't a finite number in [0, 1].
        VerifierError: If tests/test.sh wrote no reward, or an unreadable one.
    """
    name, _, body = listing.partition('\n')
    components: dict[str, float] | None = None
    mean = ''
    try:
        if name == 'reward.txt':
            score = float(body)
        elif name == 'reward.json':
            components = {str(key): float(value) for key, value in read_json(body).items()}
            if 'reward' in components:
                score = components['reward']
            else:
                score = statistics.fmean(components.values())
                mean = f', the mean of {_names(components)}, as it has no "reward"'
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
        details=f'{name}: {score:g}{mean} (tests/test.sh exit {tests.exit_code})',
        reward_components=whole_json(components),  # after the mean: two names can become one
        metrics={'tests_exit_code': tests.exit_code},
    )


def _names(components: dict[str, float]) -> str:
    """The numbers' names, or how many they are where that is a line too long to read: the names
    are in the reward components."""
    many = len(components) > _NAMED
    return f'its {len(components)} numbers' if many else whole_text(', '.join(components))
