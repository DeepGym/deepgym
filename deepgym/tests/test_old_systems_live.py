"""An image of an older system in Docker: Debian 10, whose ``setpriv`` can't take away all the
capabilities of a newer kernel by one word, each time with the oldest Python that a run takes, and
Ubuntu 22.04, whose Node is too old for npm to install the CLIs.

Opt in with DEEPGYM_LIVE_PROVIDERS=docker.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

from deepgym import DeepGym
from deepgym.agents.versions import SUPPORTED_CLIS
from deepgym.harbor import HarborEnvironment
from deepgym.image_python import ImagePython, source_of
from deepgym.models import Action, Environment, MultiTurnEnvironment
from deepgym.sandboxes.image_steps import SESSION_TOOLS, install_clis
from tests.live_providers import needs_live
from tests.test_harbor import HELLO
from tests.test_image_python import GYM, HARBOR

pytestmark = [pytest.mark.xdist_group('live-containers'), *needs_live('docker')]

FOR_HARBOR, FOR_GYMS = 'python:3.7-slim-buster', 'python:3.8-slim-buster'
_TASK = f"""[environment]
docker_image = "{FOR_HARBOR}"
workdir = "/app"
[verifier]
network_mode = "no-network"
"""
_OUTPUT = """[[artifacts]]
source = "hello.txt"
"""
_ADDS = """from deepgym_solution import load_solution

return float(load_solution(solution_path).add(2, 3) == 5)
"""
# Passes if neither the agent, whose own status is in agent.txt, nor the verifier has a privilege.
_NOTHING_LEFT = """import json

none = {'CapInh', 'CapPrm', 'CapEff', 'CapBnd', 'CapAmb'}
held = {}
for who, path in (('agent', 'agent.txt'), ('verifier', '/proc/self/status')):
    said = dict(line.split(':\\t', 1) for line in open(path) if ':\\t' in line)
    held[who] = [int(said[name], 16) for name in (*sorted(none), 'NoNewPrivs')]
passed = all(found == [0, 0, 0, 0, 0, 1] for found in held.values())
print(json.dumps({'score': float(passed), 'passed': passed, 'details': str(held)}))
"""


@pytest.fixture(scope='module')
def dg() -> DeepGym:
    return DeepGym(mode='docker')


@pytest.mark.parametrize('outputs', ['', _OUTPUT], ids=['its whole folder', 'a declared output'])
def test_a_harbor_task_gets_its_scores(dg: DeepGym, tmp_path: Path, outputs: str) -> None:
    task = tmp_path / 'hello'
    shutil.copytree(HELLO, task)
    (task / 'task.toml').write_text(_TASK + outputs, encoding='utf-8')
    env = HarborEnvironment.from_dir(task)
    right, empty = dg.run(env, env.reference_solution), dg.run(env, '')
    assert (right.score, empty.score) == (1.0, 0.0), right.output


def test_a_gym_gets_its_scores(dg: DeepGym) -> None:
    env = Environment(task='Write add(a, b).', image=FOR_GYMS, verifier_code=_ADDS)
    right, empty = dg.run(env, 'def add(a, b):\n    return a + b\n'), dg.run(env, '')
    assert (right.score, empty.score) == (1.0, 0.0), right.output


@pytest.mark.parametrize(
    ('image', 'scripts'), [(FOR_HARBOR, HARBOR), (FOR_GYMS, HARBOR + GYM)], ids=['harbor', 'gyms']
)
def test_its_python_loads_each_file_that_an_image_runs(
    image: str, scripts: tuple[str, ...]
) -> None:
    for script in scripts:  # Together they are longer than Linux lets one argument be.
        load = ImagePython(scripts=(script,)).load('/dev/stdin')
        loaded = subprocess.run(
            ['docker', 'run', '--rm', '-i', image, 'sh', '-c', f'{load} 2>&1'],
            input=source_of('solution_runtime.py'), capture_output=True, text=True,
        )  # fmt: skip
        # Docker's own stderr tells of its download, if the machine did not have the image yet.
        assert (loaded.returncode, loaded.stdout) == (0, ''), loaded.stderr


@pytest.mark.parametrize('stops', [False, True], ids=['goes on', 'stops the agent'])
def test_nobody_in_a_session_has_a_privilege_left(dg: DeepGym, stops: bool) -> None:
    env = MultiTurnEnvironment(
        task='t', image=FOR_GYMS, final_verifier_code=_NOTHING_LEFT, stop_agent_before_grading=stops
    )
    look = Action(action_type='bash', content='cat /proc/self/status > agent.txt')
    actions = iter([look, Action(action_type='done')])
    _, result = dg.run_episode(env, lambda seen: next(actions))
    assert result.passed, result.output


def test_both_clis_are_installed_where_node_is_too_old() -> None:
    """From npm's own registry: a new release can lie there in another form."""
    step = f'{SESSION_TOOLS}\n{install_clis()}'
    done = subprocess.run(
        ['docker', 'run', '--rm', 'ubuntu:22.04', 'sh', '-c', step], capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr[-2000:]
    claude, codex = done.stdout.splitlines()[-2:]
    assert (
        SUPPORTED_CLIS['anthropic'].version in claude and SUPPORTED_CLIS['openai'].version in codex
    )
