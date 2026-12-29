"""An image of an older system in Docker: Debian 10, whose ``setpriv`` can't take away all the
capabilities of a newer kernel by one word, with the oldest Python that DeepGym's programs run on.

Opt in with DEEPGYM_LIVE_PROVIDERS=docker.
"""

import shutil
from pathlib import Path

import pytest

from deepgym import DeepGym
from deepgym.harbor import HarborEnvironment
from deepgym.models import Action, MultiTurnEnvironment
from tests.live_providers import needs_live
from tests.test_harbor import HELLO

pytestmark = [pytest.mark.xdist_group('live-containers'), *needs_live('docker')]

IMAGE = 'python:3.8-slim-buster'
_TASK = f"""[environment]
docker_image = "{IMAGE}"
workdir = "/app"
[verifier]
network_mode = "no-network"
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


def test_a_harbor_task_gets_its_scores(dg: DeepGym, tmp_path: Path) -> None:
    task = tmp_path / 'hello'
    shutil.copytree(HELLO, task)
    (task / 'task.toml').write_text(_TASK, encoding='utf-8')
    env = HarborEnvironment.from_dir(task)
    right, empty = dg.run(env, env.reference_solution), dg.run(env, '')
    assert (right.score, empty.score) == (1.0, 0.0), right.output


def test_nobody_in_a_session_has_a_privilege_left(dg: DeepGym) -> None:
    env = MultiTurnEnvironment(task='t', image=IMAGE, final_verifier_code=_NOTHING_LEFT)
    look = Action(action_type='bash', content='cat /proc/self/status > agent.txt')
    actions = iter([look, Action(action_type='done')])
    _, result = dg.run_episode(env, lambda seen: next(actions))
    assert result.passed, result.output
