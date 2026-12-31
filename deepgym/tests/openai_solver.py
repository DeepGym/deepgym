"""A stand-in for an OpenAI model that solves its task, for the tests of screens and jobs."""

from collections.abc import Callable

import pytest

from deepgym import load_environment
from tests.agents.test_api import _install, function_call, response
from tests.sdk_stubs import openai_sse


def stand_in(
    monkeypatch: pytest.MonkeyPatch, refusal_of: Callable[[dict], tuple[int, dict] | None]
) -> list[str | None]:
    """Answer each request with the solution of ``fizzbuzz``, or in a session with a call of
    ``done``, unless *refusal_of* its body gives a status and an error. Return the effort of each
    request, as they come."""
    levels: list[str | None] = []
    solution = load_environment('fizzbuzz').reference_solution

    def respond(httpx, index):
        body = sent[index]['body']
        levels.append(body.get('reasoning', {}).get('effort'))
        if refused := refusal_of(body):
            status, error = refused
            return httpx.Response(status, json=error)
        if not body.get('stream'):
            return httpx.Response(200, json=response(function_call('done', {})))
        stream = {'content-type': 'text/event-stream'}
        return httpx.Response(200, headers=stream, content=openai_sse(solution))

    sent = _install(monkeypatch, 'openai', respond)
    return levels
