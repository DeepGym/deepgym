"""What a Harbor task sets and what Harbor fills in: shown at import, run and screen, and
checked against the sandbox's lifetime before anything runs."""

import argparse
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from deepgym import DeepGym, cli_screen
from deepgym.agents.completion import Reply
from deepgym.console import job_runner
from deepgym.exceptions import IncompatibleTaskError
from deepgym.harbor import HarborEnvironment, HarborTask
from deepgym.harbor.collect import CollectHook
from deepgym.harbor.settings import TaskSettings
from deepgym.harbor.task import (
    HarborArtifact,
    _AgentTable,
    _EnvironmentTable,
    _TaskToml,
    _VerifierTable,
)
from deepgym.harbor.task_keys import unknown_keys
from tests.harbor_cli_support import StandIn, cli_service  # noqa: F401
from tests.test_harbor import TASKS, _cli
from tests.test_harbor_task_config import task_folder

IMAGE = '[environment]\ndocker_image = "fixture"\n'
ONLINE = (
    'warning: the task sets no agent network, so on E2B and Modal outside strict mode the '
    "agent gets public internet, Harbor's default"
)
# 85800 s for the agent and Harbor's default 600 s for the verifier: a day, E2B's and
# Modal's sandbox lifetime.
A_DAY = IMAGE + '[agent]\ntimeout_sec = 85800\n'


def test_unknown_keys_are_named_with_the_closest_known_key() -> None:
    config = {
        'enviroment': {},
        'flavour': 'x',
        'environment': {'docker_image': 'fixture', 'dockr_image': 'fixture'},
        'agent': {'netwrok_mode': 'no-network', 'timout_sec': 3600},
        'verifier': {
            'timeout': 60,
            'environment': {'netwrok_mode': 'public'},
            'collect': [{'command': 'true'}, {'command': 'true', 'timeout': 5}],
        },
        'artifacts': ['out', {'source': 'out', 'destnation': 'o'}],
    }
    assert unknown_keys(config) == {
        'enviroment': 'environment',
        'flavour': None,
        'environment.dockr_image': 'docker_image',
        'agent.netwrok_mode': 'network_mode',
        'agent.timout_sec': 'timeout_sec',
        'verifier.timeout': 'timeout_sec',
        'verifier.environment.netwrok_mode': 'network_mode',
        'artifacts[1].destnation': 'destination',
        'verifier.collect[1].timeout': 'timeout_sec',
    }


def test_no_key_deepgym_reads_is_unknown() -> None:
    environment = dict.fromkeys([*_EnvironmentTable.model_fields, 'memory'])
    config = {
        **dict.fromkeys([*_TaskToml.model_fields, 'schema_version', 'version', 'metadata']),
        'environment': environment,
        'agent': dict.fromkeys(_AgentTable.model_fields),
        'verifier': {
            **dict.fromkeys(_VerifierTable.model_fields),
            'environment': environment,
            'collect': [dict.fromkeys(CollectHook.model_fields)],
        },
        'artifacts': [dict.fromkeys(HarborArtifact.model_fields)],
    }
    assert unknown_keys(config) == {}


def test_no_key_harbor_knows_is_unknown() -> None:
    # The fields of Harbor's task config models (src/harbor/models/task/config.py), written
    # out by hand: DeepGym's models, which the test above reads, leave out those it ignores.
    environment = dict.fromkeys([
        'network_mode', 'allowed_hosts', 'build_timeout_sec', 'docker_image', 'os', 'cpus',
        'memory_mb', 'storage_mb', 'gpus', 'gpu_types', 'tpu', 'mcp_servers', 'env', 'skills_dir',
        'healthcheck', 'workdir', 'allow_internet',
    ])  # fmt: skip
    config = {
        **dict.fromkeys(['schema_version', 'task', 'metadata', 'solution', 'source']),
        'multi_step_reward_strategy': None,
        'steps': None,
        'environment': environment,
        'agent': dict.fromkeys(['network_mode', 'allowed_hosts', 'timeout_sec', 'user']),
        'verifier': {
            **dict.fromkeys(
                ['network_mode', 'allowed_hosts', 'timeout_sec', 'env', 'user', 'environment_mode']
            ),
            'environment': environment,
            'collect': [dict.fromkeys(['command', 'service', 'timeout_sec', 'user'])],
        },
        'artifacts': [dict.fromkeys(['source', 'destination', 'exclude', 'service'])],
    }
    assert unknown_keys(config) == {}


def test_import_shows_each_setting_and_the_keys_it_ignores(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    config = IMAGE + '[agent]\nnetwrok_mode = "no-network"\ntimout_sec = 3600\n'
    task_folder(tmp_path / 'typo', config)
    assert _cli('harbor', 'import', str(tmp_path)) == 0
    assert capsys.readouterr().out.splitlines() == [
        '  ok    typo  image=fixture  solution=no',
        '        agent: network=public (default), timeout=none (default)',
        '        verifier: network=public (default), timeout=600 s (default)',
        '        warning: ignored unknown key agent.netwrok_mode: did you mean network_mode?',
        '        warning: ignored unknown key agent.timout_sec: did you mean timeout_sec?',
        f'        {ONLINE}',
        '',
        '1 of 1 tasks parsed; no image was built. '
        'deepgym check TASK_FOLDER --mode e2b builds and grades one.',
    ]


def test_import_marks_what_the_task_sets(capsys: pytest.CaptureFixture) -> None:
    assert _cli('harbor', 'import', str(TASKS)) == 0
    hello, built = capsys.readouterr().out.split('\n  ok    ')
    assert hello.splitlines()[1:] == [
        '        agent: network=no-network (set), timeout=60 s (set)',
        '        verifier: network=no-network (set), timeout=60 s (set)',
    ]
    assert built.splitlines()[1:4] == [
        '        agent: network=public (default), timeout=none (default)',
        '        verifier: network=no-network (set), timeout=120 s (set)',
        f'        {ONLINE}',
    ]


@pytest.mark.parametrize(
    ('config', 'agent', 'verifier'),
    [
        (IMAGE, 'public (default)', 'public (default)'),
        (IMAGE + '[agent]\nnetwork_mode = "public"', 'public (set)', 'public (default)'),
        (IMAGE + '[agent]\nnetwork_mode = "allowlist"', 'no-network (set)', 'public (default)'),
        (IMAGE + 'allow_internet = false', 'no-network (set)', 'no-network (set)'),
        (IMAGE + 'network_mode = "public"', 'public (set)', 'public (set)'),
        (IMAGE + '[verifier]\nnetwork_mode = "no-network"', 'public (default)', 'no-network (set)'),
        (
            IMAGE + '[verifier.environment]\ndocker_image = "grader"\nnetwork_mode = "allowlist"',
            'public (default)',
            'allowlist (set)',
        ),
    ],
)
def test_each_network_says_whether_the_task_set_it(
    tmp_path: Path, config: str, agent: str, verifier: str
) -> None:
    task = HarborTask.from_dir(task_folder(tmp_path, config))
    agent_line, verifier_line, *warnings = TaskSettings.from_task(task).lines()
    assert agent_line.startswith(f'agent: network={agent}, ')
    assert verifier_line.startswith(f'verifier: network={verifier}, ')
    assert warnings == ([ONLINE] if agent.endswith('(default)') else [])


def test_run_shows_the_settings_before_it_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setenv('HOME', str(tmp_path / 'home'))
    folder = task_folder(tmp_path / 'typo', IMAGE + '[agent]\ntimout_sec = 3600\n')
    assert _cli('run', str(folder), '--solution', 'true') == 2  # local mode runs no Harbor task
    out = capsys.readouterr().out
    assert 'agent: network=public (default), timeout=none (default)\n' in out
    assert 'warning: ignored unknown key agent.timout_sec: did you mean timeout_sec?\n' in out


def test_qa_names_the_keys_that_it_ignores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """Such as artifacts behind a table, where the tests get no machine of their own by it."""
    monkeypatch.setenv('HOME', str(tmp_path / 'home'))
    keys = 'artifacts = ["/app/cart.py"]\n"a\\nb" = 1\n'
    folder = task_folder(tmp_path / 'last', IMAGE + keys)
    assert _cli('qa', str(folder), '--mode', 'local') == 2  # it has no solution, so QA skips it
    told = capsys.readouterr().out.splitlines()
    assert told[0] == f'Using the folder {folder.resolve()}'
    assert told[1].startswith('warning: ignored unknown key environment.artifacts')
    assert told[2] == 'warning: ignored unknown key environment.a\\nb'


@pytest.mark.parametrize(
    'config', ['artifacts = ', 'artifacts = 3', 'agent = 3', '[[environment]]']
)
def test_a_task_that_does_not_load_is_for_qa_to_judge_and_stops_no_other(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, config: str
) -> None:
    monkeypatch.setenv('HOME', str(tmp_path / 'home'))
    folders = [task_folder(tmp_path / 'good', IMAGE), task_folder(tmp_path / 'broken', config)]
    assert _cli('qa', *map(str, folders), '--mode', 'local', '--json') == 1
    told = [
        (report['environment'], report['status']) for report in json.loads(capsys.readouterr().out)
    ]
    assert told == [('good', 'skip'), ('broken', 'fail')]


def test_qa_names_a_key_once_for_a_whole_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setenv('HOME', str(tmp_path / 'home'))
    misplaced = IMAGE + 'artifacts = ["/app/cart.py"]\n'
    for name, config in {'a': misplaced, 'b': misplaced, 'c': IMAGE + 'gpuz = 1\n'}.items():
        task_folder(tmp_path / 'tasks' / name, config)
    assert _cli('harbor', 'import', str(tmp_path / 'tasks'), '--register', 'mine') == 0
    capsys.readouterr()
    artifacts = 'warning: ignored unknown key environment.artifacts'
    gpus = 'warning: ignored unknown key environment.gpuz: did you mean gpus?'
    for name, told in {
        'mine/b': [artifacts],
        'mine': [f'{artifacts} (mine/a, mine/b)', f'{gpus} (mine/c)'],
    }.items():
        assert _cli('qa', name, '--mode', 'local') == 2
        lines = capsys.readouterr().out.splitlines()
        assert [line for line in lines if line.startswith('warning: ')] == told


def test_qa_says_what_a_task_without_a_solution_lacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setenv('HOME', str(tmp_path / 'home'))
    folder = task_folder(tmp_path / 'bare', IMAGE)
    _cli('qa', str(folder), '--mode', 'local')
    said = (
        f'Skipped: {folder.name}, it has no solution/solve.sh, so QA has no right answer to check'
    )
    assert f'{said} its tests with; add one\n' in capsys.readouterr().out


@pytest.mark.parametrize('provider', ['e2b', 'modal'])
def test_timeouts_that_reach_the_lifetime_are_refused(tmp_path: Path, provider: str) -> None:
    env = HarborEnvironment.from_dir(task_folder(tmp_path, A_DAY))
    with pytest.raises(IncompatibleTaskError) as refused:
        env.check_lifetime(provider)
    assert str(refused.value) == (
        f'Task {env.name} gives its agent 85800 s and its verifier 600 s ([agent] and '
        f"[verifier] timeout_sec), 86400 s in all, which reaches {provider}'s sandbox "
        'lifetime of 86400 s: the sandbox could be gone before grading. Lower [agent] '
        'timeout_sec so the two add up to less than 86400 s.'
    )


@pytest.mark.parametrize(
    ('provider', 'config'),
    [
        ('e2b', IMAGE + '[agent]\ntimeout_sec = 85799\n'),
        ('modal', IMAGE + '[agent]\ntimeout_sec = 85799\n'),
        ('e2b', IMAGE + '[verifier]\ntimeout_sec = 86400\n'),  # no agent timeout to lower
        ('apple', A_DAY),
        ('daytona', A_DAY),
        ('docker', A_DAY),
        ('local', A_DAY),
    ],
)
def test_timeouts_short_of_the_lifetime_or_with_none_pass(
    tmp_path: Path, provider: str, config: str
) -> None:
    HarborEnvironment.from_dir(task_folder(tmp_path, config)).check_lifetime(provider)


@pytest.mark.parametrize('provider', ['e2b', 'modal'])
def test_a_run_is_refused_before_any_sandbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    env = HarborEnvironment.from_dir(task_folder(tmp_path, A_DAY))
    opened: list[str] = []
    monkeypatch.setattr('deepgym.core.check_provider', lambda p: None)
    monkeypatch.setattr('deepgym.sandboxes.sandbox_class', lambda p: opened.append)
    with pytest.raises(IncompatibleTaskError, match='sandbox lifetime of 86400 s'):
        DeepGym(mode=provider).run(env, 'true')
    assert not opened  # before any sandbox: no verdict, and nothing ran


def test_a_harbor_session_is_refused_before_any_sandbox(service: StandIn, tmp_path: Path) -> None:
    # run_episode opens a CLI agent's episode this way, with no preflight before it. With a
    # work directory, nothing but the lifetime stops it.
    config = IMAGE + 'workdir = "/app"\n[agent]\ntimeout_sec = 85800\n'
    env = HarborEnvironment.from_dir(task_folder(tmp_path, config))
    with pytest.raises(IncompatibleTaskError, match='sandbox lifetime of 86400 s'):
        DeepGym(mode='e2b').session(env)
    assert not service.opened


def test_a_screen_is_refused_before_it_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, keys: None
) -> None:
    task = task_folder(tmp_path / 'task', A_DAY)
    monkeypatch.setattr(
        'deepgym.core.DeepGym.__init__', lambda *a, **kw: pytest.fail('client started')
    )
    parser = argparse.ArgumentParser()
    cli_screen.add_arguments(parser)
    args = parser.parse_args(
        [str(task), '--agent', 'openai-completion', '--model', 'm', '--attempts', '1']
        + ['--mode', 'e2b', '--out', str(tmp_path / 'report.jsonl')]
    )
    with pytest.raises(IncompatibleTaskError, match='sandbox lifetime of 86400 s'):
        cli_screen.run(args)
    assert not (tmp_path / 'report.jsonl').exists()


def test_a_console_job_is_not_queued(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = HarborEnvironment.from_dir(task_folder(tmp_path, A_DAY))
    asked: list[str] = []
    opened: list[str] = []

    def reply(spec: object, prompt: str) -> Reply:
        asked.append(prompt)
        return Reply(text='true', response={}, stop_reason='completed', termination='completed')

    monkeypatch.setattr('deepgym.core.check_provider', lambda p: None)
    monkeypatch.setattr('deepgym.sandboxes.sandbox_class', lambda p: opened.append)
    monkeypatch.setattr('deepgym.console.jobs.unavailable', lambda agent: None)
    monkeypatch.setattr('deepgym.console.jobs.load_or_404', lambda name: env)
    monkeypatch.setattr(job_runner, 'reply', reply)
    body = {'mode': 'modal', 'agent': 'openai-completion', 'model': 'm', 'environments': ['t']}
    response = client.post('/api/jobs', json=body)
    assert response.status_code == 400, response.text
    assert 'sandbox lifetime of 86400 s' in response.json()['detail']
    assert client.get('/api/jobs').json()['total'] == 0 and not asked and not opened
