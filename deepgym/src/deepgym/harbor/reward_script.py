"""The reward rule of an exported Harbor task: DeepGym's own judge, in the standard library.

A Harbor verifier has no deepgym, so ``tests/test.sh`` runs this file's source in an
isolated Python (see :mod:`deepgym.harbor.export_parts`) on what the environment's verifier
printed, its exit code and the run's mark. It writes the reward DeepGym would give, or none.
The rules are ported from, and kept beside,
:func:`deepgym.sandbox.judge_verdict`, :func:`deepgym.sandbox.own_verdict`,
:func:`deepgym.models.checked_score`, :class:`deepgym.models.VerifierResult` and
:func:`deepgym.sandbox.check_exit`. ``tests/test_harbor_reward_parity.py`` runs this and
DeepGym's judge on one table of cases and checks they give the same reward in every one.
"""

from __future__ import annotations

import json
import math
import re
import sys
from collections.abc import Callable

REWARD_FILE = '/logs/verifier/reward.json'
SCORE_TOLERANCE = 1e-6  # deepgym.models.SCORE_TOLERANCE
MODEL_FAULTS = frozenset(  # deepgym.models.MODEL_FAULT_ERRORS
    {
        'invalid_patch',
        'patch_apply_failed',
        'test_infra_tampering',
        'policy_sandbox_failure',
        'solution_timeout',
        'solution_error',
        'desktop_action_failure',
        'capture_provider_failure',
    }
)
# The words the judge's model reads as a pass or a fail, in any letter case.
_TRUE_WORDS = frozenset({'1', 'on', 't', 'true', 'y', 'yes'})
_FALSE_WORDS = frozenset({'0', 'off', 'f', 'false', 'n', 'no'})
VERDICT_FIELDS = {
    'schema_version': 'words',
    'score': 'number',
    'passed': 'bool',
    'details': 'words?',
    'reward_components': 'numbers?',
    'metrics': 'object?',
    'seed': 'whole?',
    'truncated': 'bool',
    'error_type': 'text?',
    'cases': 'cases?',
}
"""The fields of ``deepgym.models.VerifierResult``, by the kind of value each takes."""
VERDICT_REQUIRED = frozenset({'score', 'passed'})
CASE_FIELDS = {
    'id': 'words',
    'passed': 'bool',
    'score': 'number',
    'input_summary': 'words',
    'expected_summary': 'words',
    'actual_summary': 'words',
    'error': 'words?',
    'execution_time_ms': 'number',
}
"""The fields of ``deepgym.models.CaseResult``, by the kind of value each takes."""
CASE_REQUIRED = frozenset({'passed'})
# How the judge's model reads a whole number from text: spaces around it, digits that may be
# grouped with underscores, and a fraction of zeros only.
_WHOLE_TEXT = re.compile(r'[+-]?\d+(?:_\d+)*(?:\.0+)?', re.ASCII)
# How the line begins that DeepGym's code prints as a verifier ends, with the mark reversed.
_OWN_LINE = '{{"deepgym_mark": "{}", '


class NoVerdictError(Exception):
    """The output holds no verdict the judge accepts (DeepGym's ``VerifierError``)."""


class BadScoreError(Exception):
    """A score that is not a reward (DeepGym's ``InvalidScoreError``)."""


def reward(printed: str, status: int, mark: str) -> tuple[float | None, str]:
    """Return the reward of a verifier that printed *printed* and exited *status*, or None
    for no verdict, and why.

    Once the verifier has read the agent's work (*mark* in its output), an abnormal end, a
    missing verdict or a bad score is the agent's doing: reward 0. Before that it is the
    verifier's own failure. The mark can stand anywhere with ``:past`` behind it. That is no part
    of what was printed, and says nothing if the verifier ended with exit 0, unless the agent has
    printed DeepGym's own line too (see :func:`_ended_twice`). The exit code must back the verdict,
    and a reported error that is not the model's own fault carries no reward. A verdict that
    DeepGym's code *reported* is that code's own line.
    """
    told, printed = printed, printed.replace(f'{mark}:past', '')
    read = mark in (told if status or _ended_twice(printed, mark) else printed)
    agents_zero = f"reward 0: the verifier ended with exit {status} after it read the agent's work"
    if read and status not in (0, 1, 2):
        return 0.0, agents_zero
    try:
        verdict = _verdict(_own_verdict(printed, mark))
    except (BadScoreError, NoVerdictError) as exc:
        if read:
            return 0.0, agents_zero
        return None, f'no reward: the grade ended with exit {status} and {exc}'
    score, passed = verdict['score'], verdict['passed']
    if not (status == 0 or (passed is False and (status == 1 or (status == 2 and score == 0.0)))):
        return None, f'no reward: exit {status} does not back score={score}, passed={passed}'
    if verdict.get('error_type') not in (None, *MODEL_FAULTS):
        return None, f'no reward: the verifier reported {verdict["error_type"]}'
    return score, f'reward {score}'


def _ended_twice(printed: str, mark: str) -> bool:
    """Whether *printed* has two such lines, or *mark* reversed on a line of its own in place of
    one. DeepGym's code prints one, so the other is the agent's."""
    own = mark[::-1]
    return printed.count(_OWN_LINE.format(own)) + printed.splitlines().count(own) > 1


def _own_verdict(printed: str, mark: str) -> str:
    """The line that starts with *mark* reversed, be it readable or not. All of *printed* if that
    mark stands on a line of its own instead, or nowhere. Nothing if it is there twice."""
    if _ended_twice(printed, mark):
        return ''
    _, found, line = printed.rpartition(_OWN_LINE.format(mark[::-1]))
    return '{' + line.partition('\n')[0] if found else printed


def _verdict(printed: str) -> dict[str, object]:
    """Parse the last line of *printed* that looks like a JSON object, as the judge does."""
    lines = (line.strip() for line in reversed(printed.strip().splitlines()))
    line = next((line for line in lines if line.startswith('{') and line.endswith('}')), None)
    if line is None:
        raise NoVerdictError('no verdict')
    try:
        data = json.loads(line)  # accepts NaN and Infinity, so the score check sees them
    except (ValueError, RecursionError) as exc:
        raise NoVerdictError(f'a verdict line that is not JSON: {line}') from exc
    if not isinstance(data, dict):
        raise NoVerdictError(f'a verdict line that is not an object: {line}')
    if data.get('error_type') == 'invalid_score':
        raise BadScoreError('the verifier reported an invalid score')
    if 'score' in data:
        data['score'] = _score(data['score'])
    _check_fields(data, VERDICT_FIELDS, VERDICT_REQUIRED, line)
    return data


def _score(value: object) -> float:
    """Return *value* as a reward in [0, 1], clamping only float noise."""
    try:
        score = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError) as exc:
        raise BadScoreError(f'a score that is not a number: {value!r}') from exc
    if not -SCORE_TOLERANCE <= score <= 1 + SCORE_TOLERANCE:  # also False for NaN
        raise BadScoreError(f'a score outside [0, 1]: {score!r}')
    return min(1.0, max(0.0, score))


def _check_fields(
    data: dict[str, object], fields: dict[str, str], required: frozenset[str], line: str
) -> None:
    """Check and read *data*'s fields as the judge's model does, in place.

    Like the model, every field is checked: a bad score anywhere is no verdict at all
    (:class:`BadScoreError`), and any other bad or missing field makes the line no verdict.
    """
    bad = sorted(required - data.keys())
    for name, kind in fields.items():
        if name in data:
            try:
                data[name] = _READERS[kind](data[name])
            except NoVerdictError:
                bad.append(name)
    if bad:
        raise NoVerdictError(f'a verdict line with bad or missing {", ".join(bad)}: {line}')


def _words(value: object) -> object:
    """Take any value where the judge's model keeps one as text: no reward depends on it."""
    return value


def _text(value: object) -> str:
    if isinstance(value, str):
        return value
    raise NoVerdictError(f'{value!r} is not text')


def _boolean(value: object) -> bool:
    """Read *value* as the judge's model reads a boolean."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str) and value.lower() in _TRUE_WORDS | _FALSE_WORDS:
        return value.lower() in _TRUE_WORDS
    raise NoVerdictError(f'{value!r} is not a boolean')


def _number(value: object) -> float:
    """Read *value* as the judge's model reads a float: a boolean, a number, or number text."""
    if isinstance(value, (int, float)) or (isinstance(value, str) and value.isascii()):
        try:
            return float(value)
        except (ValueError, OverflowError):
            pass
    raise NoVerdictError(f'{value!r} is not a number')


def _whole(value: object) -> int:
    """Read *value* as the judge's model reads an int."""
    if isinstance(value, int):  # a boolean too
        return int(value)
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and _WHOLE_TEXT.fullmatch(value.strip()):
        return int(value.strip().split('.')[0])
    raise NoVerdictError(f'{value!r} is not a whole number')


def _object(value: object) -> dict[str, object]:
    if isinstance(value, dict):
        return value
    raise NoVerdictError(f'{value!r} is not an object')


def _numbers(value: object) -> dict[str, float]:
    """Read reward components: numbers first, then none of them may be NaN or infinite."""
    components = {name: _number(part) for name, part in _object(value).items()}
    if not all(math.isfinite(part) for part in components.values()):
        raise BadScoreError(f'a reward component that is not finite: {components}')
    return components


def _cases(value: object) -> list[object]:
    """Read ``cases``. A case's score is checked before its other fields, as the judge's
    model does, and every case is checked."""
    if not isinstance(value, list):
        raise NoVerdictError(f'{value!r} is not a list')
    bad = False
    for case in value:
        if isinstance(case, dict) and 'score' in case:
            case['score'] = _score(case['score'])
        try:
            _check_fields(_object(case), CASE_FIELDS, CASE_REQUIRED, repr(case))
        except NoVerdictError:
            bad = True
    if bad:
        raise NoVerdictError('a case the judge cannot read')
    return value


def _optional(read: Callable[[object], object]) -> Callable[[object], object]:
    return lambda value: None if value is None else read(value)


_READERS: dict[str, Callable[[object], object]] = {
    'words': _words,
    'words?': _words,
    'text?': _optional(_text),
    'bool': _boolean,
    'number': _number,
    'whole?': _optional(_whole),
    'object?': _optional(_object),
    'numbers?': _optional(_numbers),
    'cases?': _optional(_cases),
}


def main(verdict_file: str, status: str, mark: str) -> None:
    with open(verdict_file, errors='replace') as file:
        score, why = reward(file.read(), int(status), mark)
    if score is None:
        sys.exit(why)
    print(why)
    with open(REWARD_FILE, 'w') as file:
        json.dump({'reward': score}, file)


if __name__ == '__main__':
    main(*sys.argv[1:])
