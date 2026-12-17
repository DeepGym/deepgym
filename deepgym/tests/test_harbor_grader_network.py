"""A Harbor task runs only where its tests get the network they ask for, public by default."""

import argparse
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from deepgym import DeepGym, cli_screen
from deepgym.agents.completion import Reply
from deepgym.console import job_runner
from deepgym.exceptions import IncompatibleTaskError
from deepgym.harbor import HarborEnvironment
from tests.test_harbor_task_config import task_folder

# Tests that set no network ask for public, which a Docker grader can't give them.
DOCKER_TASK = '[environment]\ndocker_image="fixture"'


@pytest.mark.parametrize(
    ('provider', 'config'),
    [
        ('docker', ''),
        ('docker', '[verifier]\nnetwork_mode="allowlist"'),
        ('e2b', 'network_mode="allowlist"'),
        ('modal', '[verifier]\nnetwork_mode="allowlist"'),
    ],
)
def test_tests_without_their_network_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: str, config: str
) -> None:
    config = '[environment]\nworkdir="/app"\ndocker_image="fixture"\n' + config
    env = HarborEnvironment.from_dir(task_folder(tmp_path, config))
    opened: list[str] = []
    monkeypatch.setattr('deepgym.core.check_provider', lambda p: None)
    monkeypatch.setattr('deepgym.sandboxes.sandbox_class', lambda p: opened.append)
    with pytest.raises(IncompatibleTaskError, match='network_mode "(public|allowlist)"'):
        DeepGym(mode=provider).run(env, 'true')
    assert not opened  # before any sandbox: no verdict, and nothing ran


# A Docker grader has no network, and E2B and Modal give an allowlist grader none. Apple
# container and Daytona graders keep theirs unless the tests set no-network.
OFFLINE = {
    ('public', 'docker'),
    ('allowlist', 'docker'),
    ('allowlist', 'e2b'),
    ('allowlist', 'modal'),
}


@pytest.mark.parametrize('provider', ['apple', 'daytona', 'docker', 'e2b', 'modal'])
@pytest.mark.parametrize('network', ['public', 'allowlist', 'no-network'])
def test_graders_get_the_network_their_tests_ask_for(
    tmp_path: Path, provider: str, network: str
) -> None:
    config = f'[environment]\ndocker_image="fixture"\n[verifier]\nnetwork_mode="{network}"'
    env = HarborEnvironment.from_dir(task_folder(tmp_path, config))
    if (network, provider) in OFFLINE:
        with pytest.raises(IncompatibleTaskError):
            env.check_grader_network(provider)
    else:
        env.check_grader_network(provider)


def test_a_screen_refuses_the_task_before_asking_the_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, keys: None
) -> None:
    task = task_folder(tmp_path / 'task', DOCKER_TASK)
    monkeypatch.setattr('deepgym.core.check_provider', lambda p: None)
    monkeypatch.setattr(
        'deepgym.screen_runner.openai_reply',
        lambda *a, **kw: pytest.fail('the model was asked for an attempt it cannot get graded'),
    )
    parser = argparse.ArgumentParser()
    cli_screen.add_arguments(parser)
    args = parser.parse_args(
        [str(task), '--agent', 'openai-completion', '--model', 'm', '--attempts', '1']
        + ['--mode', 'docker', '--out', str(tmp_path / 'report.jsonl')]
    )
    with pytest.raises(IncompatibleTaskError, match='network_mode "public"'):
        cli_screen.run(args)
    assert not (tmp_path / 'report.jsonl').exists()


def test_a_console_job_with_the_task_is_not_queued(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = HarborEnvironment.from_dir(task_folder(tmp_path, DOCKER_TASK))
    asked: list[str] = []

    def reply(spec: object, prompt: str) -> Reply:
        asked.append(prompt)
        return Reply(text='true', response={}, stop_reason='completed', termination='completed')

    monkeypatch.setattr('deepgym.core.check_provider', lambda p: None)
    monkeypatch.setattr('deepgym.console.jobs.unavailable', lambda agent: None)
    monkeypatch.setattr('deepgym.console.jobs.load_or_404', lambda name: env)
    monkeypatch.setattr(job_runner, 'reply', reply)
    body = {'mode': 'docker', 'agent': 'openai-completion', 'model': 'm', 'environments': ['t']}
    response = client.post('/api/jobs', json=body)
    assert response.status_code == 400, response.text
    assert 'network_mode "public"' in response.json()['detail']
    assert client.get('/api/jobs').json()['total'] == 0 and not asked
