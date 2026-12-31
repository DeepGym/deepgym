"""Many servers take the effort ``max`` but not ``ultra``. Each says so in words of its own, or
fails. A model behind one gets its score from a screen and from a job of the UI, for a single answer
and in a session with tools."""

import pytest
from fastapi.testclient import TestClient

from deepgym import DeepGym, load_environment
from deepgym.screen_runner import make_runner
from tests.agents.gateway_refusals import ADDRESS, REFUSED
from tests.console_jobs_support import serve_env, start_job, wait_job
from tests.http_app import App, app_env
from tests.openai_solver import stand_in

PASSES = 'print(\'{"score":1.0,"passed":true}\')'
TAKE_MAX = {name: row[1:] for name, row in REFUSED.items() if row[0] == 'max'}


@pytest.fixture(params=TAKE_MAX.values(), ids=TAKE_MAX)
def asked(
    request: pytest.FixtureRequest, keys: None, monkeypatch: pytest.MonkeyPatch
) -> list[str | None]:
    """The effort of each request to a model behind such a server."""
    monkeypatch.setenv('OPENAI_BASE_URL', ADDRESS)
    return stand_in(
        monkeypatch, lambda body: request.param if body['reasoning']['effort'] == 'ultra' else None
    )


@pytest.mark.parametrize('agent', ['openai-completion', 'openai-tool'])
def test_a_screen_scores_the_model(agent: str, asked: list[str | None], app: App) -> None:
    env = load_environment('fizzbuzz')
    if agent == 'openai-tool':
        env = app_env(app.url, final_verifier_code=PASSES)

    attempt = make_runner(DeepGym(mode='local'), agent)(env, 'm', 1)

    assert (attempt.score, attempt.effort, asked[-1]) == (1, 'max', 'max')


@pytest.mark.parametrize('agent', ['openai-completion', 'openai-tool'])
def test_a_job_scores_the_model(
    agent: str,
    asked: list[str | None],
    client: TestClient,
    app: App,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if agent == 'openai-tool':
        serve_env(monkeypatch, app_env(app.url, name='triage', final_verifier_code=PASSES))

    job = start_job(client, environments=['fizzbuzz'], agent=agent, model='m')

    assert wait_job(client, job['id'])['passed'] == 1
    assert asked[-1] == 'max'
