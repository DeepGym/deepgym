"""The answer both servers give a request that fails validation."""

import json
import math
import sys

import pytest
from fastapi.exceptions import RequestValidationError

from deepgym.request_errors import validation_error

MISSING = {'type': 'missing', 'loc': ['body', 'name'], 'msg': 'Field required'}


async def _answered(refused_input: object) -> dict:
    """The one error answered for *refused_input*, read as strictly as a browser reads JSON."""
    refusal = RequestValidationError([{**MISSING, 'input': refused_input}])
    response = await validation_error(None, refusal)
    assert (response.status_code, response.headers['content-type']) == (422, 'application/json')
    (error,) = json.loads(response.body, parse_constant=pytest.fail)['detail']
    return error


async def test_an_input_json_can_write_is_sent_back() -> None:
    refused = {'name': 'café', 'quote': '\ud800', 'repeats': 1e300}

    error = await _answered(refused)

    assert error == {**MISSING, 'input': refused}


@pytest.mark.parametrize(
    'unwritable',
    [math.inf, -math.inf, math.nan, b'\xff\xfe'],
    ids=['inf', '-inf', 'nan', 'bytes that are not UTF-8'],
)
async def test_an_input_holding_what_json_cannot_write_is_left_out(unwritable: object) -> None:
    error = await _answered({'repeats': [unwritable]})

    assert error == MISSING


async def test_an_input_nested_too_deep_to_write_is_left_out() -> None:
    deep: list = []
    for _ in range(2 * sys.getrecursionlimit()):
        deep = [deep]

    error = await _answered(deep)

    assert error == MISSING
