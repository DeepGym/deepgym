"""Slips in a call of DeepGym that would only show as answers that score 0."""

from __future__ import annotations

import re
from contextlib import suppress
from typing import TYPE_CHECKING

from deepgym.verifier_template import NOT_PYTHON, parse_python

if TYPE_CHECKING:
    from deepgym.models import Environment, RunResult

_UNREADABLE = re.compile(r'\b(Syntax|Indentation|JSONDecode)Error\b')
"""What Python calls a text that is no code, and no JSON."""

_WHOLE_REPLY = (
    "If this is a model's whole reply, take the answer out of it first: extract_code(reply, env) "
    'from deepgym.integrations.verl.'
)


def refuse_one_text(outputs: object) -> None:
    """Refuse one text where a batch takes a list: each of its characters would be an answer.

    Raises:
        TypeError: If *outputs* is a text.
    """
    if isinstance(outputs, str):
        raise TypeError('a batch takes a list of answers, not one text: pass it as [text]')


def with_reply_hint(result: RunResult, env: Environment, answer: str) -> RunResult:
    """*result* of *answer*. If that has its code in a fence, as a model's reply does, and so is no
    Python, the output also names what takes the code out. The score stays as it is."""
    errors = [result.output, *(case.error or '' for case in result.cases or ())]
    if result.passed or not any(map(_UNREADABLE.search, errors)):
        return result
    from deepgym.integrations.verl import extract_code  # it imports the client

    if extract_code(answer, env) == answer:
        return result
    with suppress(*NOT_PYTHON):
        parse_python(answer)
        return result  # the fence stands in one of its texts
    return result.model_copy(update={'output': f'{result.output}\n{_WHOLE_REPLY}'.lstrip()})
