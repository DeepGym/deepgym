"""Exporting multi-turn environments, whose agent works in a folder, as Harbor tasks: what
the export writes, and the tasks it refuses."""

import subprocess
import sys
from pathlib import Path

import pytest

from deepgym.computer_use import ComputerUseEnvironment
from deepgym.exceptions import DeepGymError
from deepgym.factory.scaffold import scaffold
from deepgym.harbor import HarborEnvironment, HarborTask, export_environment
from deepgym.harbor.export_parts import NEEDS_GIT
from deepgym.judge import RUNTIME_SOURCE
from deepgym.models import Action, MultiTurnEnvironment, VolumeMount
from deepgym.registry import load_environment_dir
from deepgym.tools import HttpRoute, HttpTool
from deepgym.verifier_template import guard_crashes

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib


_FAILS = "import json\n\nprint(json.dumps({'score': 0.0, 'passed': False}))\nraise SystemExit(1)\n"
"""A final verifier that fails every episode, for tasks nothing here grades."""


def _fix_amounts(tmp_path: Path) -> MultiTurnEnvironment:
    """The scaffolded multi-turn task: amounts.py starts with a bug, the final verifier grades it
    through load_solution and the reference actions write the fix."""
    env = load_environment_dir(scaffold('fix_amounts', 'multi-turn', tmp_path / 'source'))
    assert isinstance(env, MultiTurnEnvironment)
    return env


def test_export_round_trips_a_multi_turn_cli_task(tmp_path: Path) -> None:
    env = _fix_amounts(tmp_path)
    folder = export_environment(env, tmp_path)

    task = HarborTask.from_dir(folder)

    assert task.name == 'fix_amounts'
    assert task.instruction == (
        f'{env.task.rstrip()}\n\n'
        'Work in `/app`: the files there when you stop are what is graded.\n'
    )
    assert (task.workdir, task.verifier_network) == ('/app', 'no-network')
    assert task.verifier_timeout_sec == env.timeout_per_step + 60
    # The whole work directory goes to the verifier, whose image is the task's own.
    assert task.resolved_artifacts('/app') == (('/app', ()),)
    assert task.verifier_dockerfile == folder / 'tests' / 'Dockerfile'
    # A session runs the final verifier as it is, but for the crash guard.
    verifier = task.tests['deepgym/judge/verifier.py'].decode()
    assert verifier == guard_crashes(env.final_verifier_code)
    assert task.tests['deepgym/runtime/deepgym_solution.py'].decode() == RUNTIME_SOURCE
    assert 'deepgym/solution/solution.py' not in task.tests
    assert env.reference_actions is not None
    assert sorted(task.solution) == ['solve.sh', 'steps/1']
    assert task.solution['steps/1'].decode() == env.reference_actions[0].content
    assert HarborEnvironment.from_task(task).reference_solution is not None


def test_exported_multi_turn_task_carries_the_work_directory_and_its_setup(
    tmp_path: Path,
) -> None:
    scaffolded = _fix_amounts(tmp_path)
    env = scaffolded.model_copy(
        update={
            'files': {**scaffolded.files, 'data/notes.txt': 'keep me\n'},
            'setup_script': 'git init -q .',
            'setup_code': 'print("ready")\n',
            'image': 'python:3.11-slim',
        }
    )
    folder = export_environment(env, tmp_path)

    config = tomllib.loads((folder / 'task.toml').read_text())
    context = folder / 'environment'
    files = {
        path.relative_to(context / 'files').as_posix(): path.read_text()
        for path in (context / 'files').rglob('*')
        if path.is_file()
    }

    assert config['artifacts'] == ['/app']
    assert config['task']['name'] == 'deepgym/fix_amounts'
    assert config['agent'] == {'user': 'agent', 'network_mode': 'no-network'}
    assert config['verifier'] == {
        'timeout_sec': env.timeout_per_step + 60,
        'environment_mode': 'separate',
        'environment': {'network_mode': 'no-network'},
    }
    assert files == env.files
    assert (context / 'setup.sh').read_text() == env.setup_script
    assert (context / 'setup.py').read_text() == env.setup_code
    # The verifier's image is the environment's base image with an empty work directory and
    # the tests inside: nothing of the starting state is there for the agent's folder to
    # land on.
    assert (folder / 'tests' / 'Dockerfile').read_text().splitlines() == [
        'FROM python:3.11-slim',
        'RUN rm -rf /app && mkdir -p /app',
        'COPY . /tests',
        NEEDS_GIT.rstrip(),
    ]
    # Setup runs as the agent, in a session's order, and the agent's image ends as root.
    assert (context / 'Dockerfile').read_text().splitlines() == [
        'FROM python:3.11-slim',
        'RUN useradd --create-home agent && mkdir -p /app && chown agent:agent /app',
        'WORKDIR /app',
        NEEDS_GIT.rstrip(),  # which the setup calls
        'COPY --chown=agent:agent files/ /app/',
        'RUN chmod -R u=rwX,go=rX /app',
        'COPY --chown=agent:agent setup.sh /opt/deepgym-setup.sh',
        'USER agent',
        'RUN bash /opt/deepgym-setup.sh',
        'USER root',
        'RUN rm /opt/deepgym-setup.sh',
        'COPY --chown=agent:agent setup.py /app/_setup.py',
        'USER agent',
        'RUN chmod 644 _setup.py && python3 _setup.py',
        'USER root',
    ]


@pytest.mark.parametrize(
    'calls',
    [
        {'final_verifier_code': f"import subprocess\n\nsubprocess.run(['git', 'log'])\n{_FAILS}"},
        {'setup_script': 'git init -q .'},
        {'setup_code': "import os\n\nos.system('git init')\n"},
        {'reference_actions': [Action(action_type='bash', content='git commit -am fix')]},
    ],
    ids=lambda calls: next(iter(calls)),
)
def test_both_images_get_git_where_the_gym_calls_it(
    tmp_path: Path, calls: dict[str, object]
) -> None:
    """Before the setup, which runs while the agent's image is built."""
    env = _fix_amounts(tmp_path)
    plain = export_environment(env, tmp_path / 'plain')
    folder = export_environment(env.model_copy(update=calls), tmp_path / 'git')

    for image in ('environment', 'tests'):
        assert 'git' not in (plain / image / 'Dockerfile').read_text()
        before, found, _ = (folder / image / 'Dockerfile').read_text().partition(NEEDS_GIT)
        assert found and 'setup' not in before


def test_exported_multi_turn_scripts_are_valid_bash_and_grade_the_work_directory(
    tmp_path: Path,
) -> None:
    folder = export_environment(_fix_amounts(tmp_path), tmp_path)

    for script in ('test.sh', 'judge.sh', 'judge_setup.sh', '../solution/solve.sh'):
        assert subprocess.run(['bash', '-n', str(folder / 'tests' / script)]).returncode == 0
    test_sh = (folder / 'tests' / 'test.sh').read_text()
    judge_sh = (folder / 'tests' / 'judge.sh').read_text()
    # The verifier runs in the folder it grades, with no solution argument, and counts
    # reading that folder as consulting the agent's work.
    command = "cd /app && DEEPGYM_LIMIT=30 exec python3 /opt/deepgym/judge/verifier.py'\n"
    assert judge_sh.endswith(command) and ' DEEPGYM_POLICY_DIR=/app ' in judge_sh
    # A gym with one answer that runs as a session sets the limit of its calls by itself.
    assert 'DEEPGYM_CASE_TIMEOUT' not in judge_sh
    judge = 'bash /tests/judge.sh > /opt/deepgym/verdict.out'
    assert 'setpriv' in test_sh and '--reuid=dgsolver' in test_sh
    # Root takes the folder over before the verifier reads it, and the verifier runs only
    # if that worked.
    takeover = test_sh.index(" python3 -I - /app 30 > /opt/deepgym/verdict.out <<'EOF'\n")
    owned = test_sh.index("\nsubprocess.run(['chmod', '-R', 'a-st,go-w', root], check=True)\nEOF\n")
    assert "\nsubprocess.run(['chown', '-hR', '0:0', root], check=True)\n" in test_sh
    assert (
        takeover < owned < test_sh.index('\nif [ "$status" -eq 0 ]; then\n') < test_sh.index(judge)
    )
    assert test_sh.index('rm -f /logs/verifier/reward.json') < test_sh.index(judge)
    assert test_sh.index("sh -c 'kill -9 -1'") < test_sh.rindex('python3 -I - ')
    assert test_sh.index('cd / ') < test_sh.index('python3')
    interpreters = [line for line in test_sh.splitlines() if 'python3' in line or 'bash /' in line]
    assert interpreters and all(line.startswith('/usr/bin/env -i ') for line in interpreters)


_TOOL = HttpTool(
    name='bugs',
    description='The bug tracker.',
    base_url='http://127.0.0.1:8080',
    routes=(HttpRoute(method='GET', path='/rest/bug'),),
)


def _task(**changes: object) -> MultiTurnEnvironment:
    return MultiTurnEnvironment(
        **{'name': 'task', 'task': 't', 'final_verifier_code': _FAILS, **changes}
    )


@pytest.mark.parametrize(
    ('env', 'reason'),
    [
        (_task(desktop=True), 'needs a desktop'),
        (ComputerUseEnvironment(name='task', task='t', final_verifier_code=_FAILS), 'desktop'),
        (_task(tools=(_TOOL,), allowed_actions=frozenset({'tool', 'done'})), 'API tools'),
        (_task(root_service_start='service postgresql start'), 'root_service_start'),
        (_task(step_verifier_code=_FAILS), 'step verifier'),
        (_task(volumes=(VolumeMount(volume_id='evidence', mount_path='/evidence'),)), 'volumes'),
        (_task(final_verifier_code=''), 'no final verifier'),
        (_task(final_verifier_code=f'home = "DEEPGYM_AGENT_HOME"\n{_FAILS}'), "agent's home"),
        (_task(final_verifier_code=f'reply = "DEEPGYM_FINAL_REPLY"\n{_FAILS}'), 'final reply'),
        (_task(snapshot='tools-v2'), 'snapshot'),
        (_task().model_copy(update={'files': {'../outside.txt': ''}}), 'starting file'),
        (_task().model_copy(update={'files': {'/etc/motd': ''}}), 'starting file'),
        (_task(reference_actions=[Action(action_type='cli', content='agent')]), 'cli action'),
    ],
)
def test_export_refuses_a_multi_turn_task_a_harbor_task_cannot_carry(
    tmp_path: Path, env: MultiTurnEnvironment, reason: str
) -> None:
    with pytest.raises(DeepGymError, match=reason):
        export_environment(env, tmp_path)
    assert not (tmp_path / 'task').exists()
