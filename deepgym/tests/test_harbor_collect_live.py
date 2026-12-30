"""A Harbor task's collect hooks on real containers: each one finds the server that the answer left
running, also the last.

Opt in by naming each provider in DEEPGYM_LIVE_PROVIDERS, e.g. docker,apple.
"""

from pathlib import Path

import pytest

from deepgym import DeepGym
from deepgym.harbor import HarborEnvironment
from tests.live_providers import needs_live
from tests.test_harbor_task_config import task_folder

pytestmark = pytest.mark.xdist_group('live-containers')

_PROVIDERS = [pytest.param(name, marks=needs_live(name)) for name in ('apple', 'docker')]

# Only root can get to what the first hook writes, until the agent's user gets it.
_TASK = """
artifacts = ["/srv/new/by-root", "/tmp/by-nobody"]
[environment]
docker_image = "python:3.12-slim"
workdir = "/app"
[verifier]
network_mode = "no-network"
[[verifier.collect]]
command = '''umask 077; mkdir /srv/new && ASK > /srv/new/by-root'''
[[verifier.collect]]
command = '''ASK > /tmp/by-nobody'''
user = "nobody"
"""
_ASK = (
    'python3 -I -c "import urllib.request as r; '
    """print(r.urlopen('http://127.0.0.1:8111/said').read())\""""
)
_TESTS = """
grep yes /srv/new/by-root && grep yes /tmp/by-nobody && reward=1
echo ${reward:-0} > /logs/verifier/reward.txt
"""
# It leaves shared memory as well, as PostgreSQL does.
_ANSWER = """
echo WORD > said
ipcmk -M 64
(setsid nohup python3 -m http.server 8111 --bind 127.0.0.1 > /dev/null 2>&1 &)
until python3 -c "import socket; socket.create_connection(('127.0.0.1', 8111))"; do sleep 0.1; done
"""


@pytest.mark.parametrize('provider', _PROVIDERS)
def test_each_hook_finds_the_server_that_the_answer_left(provider: str, tmp_path: Path) -> None:
    task = task_folder(tmp_path / 'task', _TASK.replace('ASK', _ASK))
    (task / 'tests/test.sh').write_text(_TESTS, encoding='utf-8')
    dg, env = DeepGym(mode=provider), HarborEnvironment.from_dir(task)

    right, wrong = (dg.run(env, _ANSWER.replace('WORD', word)) for word in ('yes', 'no'))

    assert (right.score, wrong.score) == (1.0, 0.0), right.stderr
