"""An exported task's reward rule against DeepGym's own judge, on one table of cases.

``deepgym.harbor.reward_script`` ports :func:`deepgym.sandbox.judge_verdict`, the fields of
:class:`deepgym.models.VerifierResult` and :func:`deepgym.sandbox.check_exit` to the
standard library for test.sh. Every verdict line below runs with each exit code, before and
after the verifier read the agent's work, through both: DeepGym's judge here, and the
parser an export writes, as test.sh runs it.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from deepgym.exceptions import VerifierError
from deepgym.harbor import reward_script
from deepgym.models import (
    MODEL_FAULT_ERRORS,
    SCORE_TOLERANCE,
    CaseResult,
    VerifierResult,
    Words,
)
from deepgym.sandbox import check_exit, judge_verdict
from tests.test_harbor_export import _MARK, exported_parser, run_parser

LINES = [
    # Verdicts the judge takes.
    '{"score": 1.0, "passed": true}',
    '{"score": 0.4, "passed": false}',
    '{"score": 1, "passed": true}',
    '{"score": 0.0, "passed": false, "error_type": "invalid_patch"}',
    '{"score": 0.0, "passed": false, "error_type": "runtime_error"}',
    '{"score": 0.0, "passed": false, "error_type": "verifier_error"}',
    '{"score": 1.0, "passed": true, "error_type": "sandbox_error"}',
    '{"score": 1.0, "passed": true, "error_type": "solution_error"}',
    '{"score": 1.0, "passed": true, "details": null, "error_type": null}',
    '{"score": 1.0, "passed": true, "extra_key": [1, 2]}',
    '{"score": 1.0, "passed": true, "details": 5, "schema_version": 1.0}',
    '{"score": 0.4, "passed": false, "details": ["a", {"b": null}]}',
    '{"score": 1.0, "passed": true, "cases": [{"id": 1, "passed": true, "input_summary": [1]}]}',
    '{"score": 1.0, "passed": true, "cases": [{"id": null, "passed": true, "error": false}]}',
    '{"score": 1.0, "passed": true, "cases": [{"passed": true, "expected_summary": null}]}',
    '{"score": 1.0, "passed": true, "cases": [{"passed": true, "actual_summary": 3.5}]}',
    '{"score": 1.0, "passed": true, "score": 0.0}',
    # The judge's model reads booleans, numbers and whole numbers from other values too.
    '{"score": 1.0, "passed": 1}',
    '{"score": 1.0, "passed": 1.0}',
    '{"score": 0.4, "passed": 0.0}',
    '{"score": 1.0, "passed": "yes"}',
    '{"score": 0.3, "passed": "No"}',
    '{"score": 1.0, "passed": "TRUE"}',
    '{"score": 1.0, "passed": "On"}',
    '{"score": 0.4, "passed": "F"}',
    '{"score": "1.0", "passed": true}',
    '{"score": "0.5", "passed": false}',
    '{"score": " 1.0 ", "passed": true}',
    '{"score": true, "passed": true}',
    '{"score": 1.0000001, "passed": true}',
    '{"score": -0.0000001, "passed": false}',
    '{"score": 1.0, "passed": true, "truncated": "yes"}',
    '{"score": 1.0, "passed": true, "truncated": 1}',
    '{"score": 1.0, "passed": true, "truncated": "no"}',
    '{"score": 1.0, "passed": true, "seed": "3"}',
    '{"score": 1.0, "passed": true, "seed": " 3.00 "}',
    '{"score": 1.0, "passed": true, "seed": 3.0}',
    '{"score": 1.0, "passed": true, "seed": true}',
    '{"score": 1.0, "passed": true, "reward_components": {"a": "0.5"}}',
    '{"score": 1.0, "passed": true, "reward_components": {"a": true}}',
    '{"score": 1.0, "passed": true, "metrics": {"a": NaN}}',
    '{"score": 1.0, "passed": true, "cases": [{"passed": "t", "score": "0.5"}]}',
    '{"score": 1.0, "passed": true, "cases": [{"passed": 1.0}]}',
    '{"score": 1.0, "passed": true, "cases": [{"passed": true, "execution_time_ms": "5"}]}',
    '{"score": 1.0, "passed": true, "cases": [{"passed": true, "execution_time_ms": NaN}]}',
    # Lines that hold no verdict.
    '{oops}',
    '"passed": null',
    'no verdict at all',
    '',
    '{"passed": true}',
    '{"score": 1.0}',
    '{"score": 1.0, "passed": null}',
    '{"score": 0.0, "passed": null}',
    '{"score": 1.0, "passed": "maybe"}',
    '{"score": 1.0, "passed": [1]}',
    '{"score": 1.0, "passed": 2}',
    '{"score": 1.0, "passed": " yes"}',
    '{"score": 1.0, "passed": "true "}',
    '{"score": 1.0, "passed": "1.0"}',
    '{"score": 1.0, "passed": true, "truncated": null}',
    '{"score": 1.0, "passed": true, "seed": "abc"}',
    '{"score": 1.0, "passed": true, "seed": "3.5"}',
    '{"score": 1.0, "passed": true, "seed": 3.5}',
    '{"score": 1.0, "passed": true, "metrics": []}',
    '{"score": 1.0, "passed": true, "reward_components": {"a": "x", "b": NaN}}',
    '{"score": 1.0, "passed": true, "cases": [{"passed": "maybe"}]}',
    '{"score": 1.0, "passed": true, "cases": [{"score": 1.0}]}',
    '{"score": 1.0, "passed": true, "error_type": 5}',
    '{"score": 1.0, "passed": true, "cases": {"a": 1}}',
    '{"a": ' + '[' * 5000 + ']' * 5000 + '}',  # too deep to read on Python 3.10 and 3.11
    # Scores that are no reward: no verdict before the read, the agent's 0 after.
    '{"score": "abc", "passed": false}',
    '{"score": "", "passed": true}',
    '{"score": [1], "passed": true}',
    '{"score": NaN, "passed": true}',
    '{"score": "NaN", "passed": true}',
    '{"score": Infinity, "passed": true}',
    '{"score": 1e400, "passed": true}',
    '{"score": 1' + '0' * 400 + ', "passed": true}',  # a whole number no float holds
    '{"score": 2.0, "passed": true}',
    '{"score": null, "passed": true}',
    '{"passed": true, "error_type": "invalid_score"}',
    '{"score": 1.0, "passed": true, "reward_components": {"a": NaN}}',
    '{"score": 1.0, "passed": true, "reward_components": {"a": 1e400}}',
    '{"score": 1.0, "passed": true, "cases": [{"passed": true, "score": 5}]}',
    '{"score": 1.0, "passed": "maybe", "cases": [{"passed": true, "score": 5}]}',
    # Which line counts.
    '{"score": 1.0, "passed": true}\n{oops}',
    '{oops}\n{"score": 1.0, "passed": true}',
    '{"score": 1.0, "passed": true}\r\n',
    '  {"score": 1.0, "passed": true}  ',
    '99 %\r{"score": 1.0, "passed": true}\x0cbye',
    '{"score": 1.0, "passed": true, "details": "a\u2028b\u2029c\x85"}',
    'a server logs this\u2028{"score": 1.0, "passed": true}',
    '{"score": 1.0, "passed": true}\n{"level": 30, "msg": "a server logs this"}',
    '{"level": 30, "msg": "a server logs this"}',
]
_ENDED = _MARK[::-1]
_OWN = f'{{"deepgym_mark": "{_ENDED}", '
_ENDED_TWICE = [  # The answer printed the mark too, so there is no verdict.
    f'{_OWN}"score": 1.0, "passed": true}}\n{_OWN}"score": 0.4, "passed": false}}',
    f'{_OWN}"score": 1.0, "passed": true}}\n{{"score": 0.4, "passed": false}}\n{_ENDED}',
    f'{_OWN}"score": 1.0, "passed": true}}\n{{"status": "failed"}}\n{_ENDED}\n',
    f'{_ENDED}\n{_OWN}"score": 1.0, "passed": true}}\n{{"score": 0.4, "passed": false}}',
]
OWN_LINES = [
    f'{_OWN}"score": 1.0, "passed": true}}\n{{"level": 30, "msg": "a server logs this"}}',
    f'{_OWN}"score": 0.4, "passed": false}}\n{{"score": 1.0, "passed": true}}',
    # A server broke it apart, and above it is a verdict that the answer printed.
    f'{{"score": 1.0, "passed": true}}\n{_OWN}"score": 0.4, "passed": fa\nlse}}',
    # The verifier printed no verdict, whatever else did, or nobody can tell whose the last one is.
    f'{{"score": 1.0, "passed": true}}\n{_OWN}"verdict": null}}',
    f'{{"score": 1.0, "passed": true, "details": "a\u2028b"}}\n{_OWN}"verdict": null}}',
    f'{{"score": 1.0, "passed": true}}\n{_ENDED}\n{{"score": 0.4, "passed": false}}',
    # Without a line break of its own, the verdict still stays apart from what a server prints.
    f'{{"score": 0.4, "passed": false}}\n{_ENDED}\nlistening',
    *_ENDED_TWICE,
    # It was killed before it could say anything.
    '{"score": 0.4, "passed": false}',
]
"""What a run printed in which DeepGym's code says which verdict is the verifier's."""
STATUSES = (0, 1, 2, 3, 137)

# What each kind of field in the port stands for in the judge's model.
KINDS = {
    'words': str,
    'words?': Words | None,
    'text?': str | None,
    'bool': bool,
    'number': float,
    'whole?': int | None,
    'object?': dict[str, Any] | None,
    'numbers?': dict[str, float] | None,
    'cases?': list[CaseResult] | None,
}
# The validators of the judge's models. The port copies the ones that can refuse a line: a
# reward component or a case score that is not finite is a bad score. The other three only
# change a case's own fields (a time that is not finite reads as 0, an empty error as none, a
# failed case without a score scores 0), never the reward or whether the line is a verdict.
VALIDATORS = {
    VerifierResult: {'check_components'},
    CaseResult: {
        'check_score',
        'no_error',
        'zero_non_finite_time',
        'no_credit_for_unscored_failure',
    },
}


def judge_reward(printed: str, status: int) -> float | None:
    """The reward DeepGym gives a verifier that printed *printed* and exited *status*:
    None where it has no verdict."""
    try:
        executed = judge_verdict(printed, '', status, _MARK)
        verdict = executed.verifier_result
        check_exit(executed.exit_code, verdict.score, verdict.passed)
    except VerifierError:
        return None
    return verdict.score if verdict.error_type in (None, *MODEL_FAULT_ERRORS) else None


def exported_reward(parser: str, folder: Path, printed: str, status: int) -> float | None:
    code, logs = run_parser(parser, folder, printed, status)
    written = logs / 'reward.json'
    assert (code == 0) == written.exists(), 'a reward with a failed exit, or none with exit 0'
    return json.loads(written.read_text())['reward'] if code == 0 else None


def test_the_export_gives_the_reward_deepgyms_judge_gives(tmp_path: Path) -> None:
    parser = exported_parser(tmp_path / 'export')
    differ = []
    cases = itertools.product([*LINES, *OWN_LINES], STATUSES, (False, True))
    for number, (line, status, read) in enumerate(cases):
        printed = f'{_MARK}\n{line}' if read else line
        judge = judge_reward(printed, status)
        exported = exported_reward(parser, tmp_path / str(number), printed, status)
        if exported != judge:
            differ.append(
                f'read={read} exit={status} {line[:80]}: judge {judge}, export {exported}'
            )
    assert differ == []


@pytest.mark.parametrize(
    'line',
    [
        *[*LINES[:2], 'no verdict at all', '{"score": NaN, "passed": true}'],
        *[*OWN_LINES[:2], *_ENDED_TWICE],
    ],
)
def test_the_mark_can_stand_in_the_middle_of_a_line(tmp_path: Path, line: str) -> None:
    """Behind it is ``:past`` then. It says nothing where the verifier ended with exit 0, unless
    the answer printed DeepGym's own line too."""
    parser = exported_parser(tmp_path / 'export')
    for number, (at, status) in enumerate(itertools.product((0, 9, len(line)), STATUSES)):
        printed = f'{line[:at]}{_MARK}:past{line[at:]}'
        as_if = f'{_MARK}\n{line}' if status or line in _ENDED_TWICE else line
        reward = judge_reward(as_if, status)
        assert judge_reward(printed, status) == reward
        assert exported_reward(parser, tmp_path / str(number), printed, status) == reward


@pytest.mark.parametrize(
    ('fields', 'required', 'model'),
    [
        (reward_script.VERDICT_FIELDS, reward_script.VERDICT_REQUIRED, VerifierResult),
        (reward_script.CASE_FIELDS, reward_script.CASE_REQUIRED, CaseResult),
    ],
    ids=['verdict', 'case'],
)
def test_the_port_reads_every_field_of_the_judges_model(
    fields: dict[str, str], required: frozenset[str], model: type[BaseModel]
) -> None:
    """A field added to, removed from or retyped in the judge's model fails here until the
    port reads it the same way."""
    model_fields = model.model_fields
    assert {name: KINDS[kind] for name, kind in fields.items()} == {
        name: field.annotation for name, field in model_fields.items()
    }
    assert required == {name for name, field in model_fields.items() if field.is_required()}
    decorators = model.__pydantic_decorators__
    assert {*decorators.field_validators, *decorators.model_validators} == VALIDATORS[model]


def test_the_port_keeps_deepgyms_constants() -> None:
    assert reward_script.MODEL_FAULTS == MODEL_FAULT_ERRORS
    assert reward_script.SCORE_TOLERANCE == SCORE_TOLERANCE
