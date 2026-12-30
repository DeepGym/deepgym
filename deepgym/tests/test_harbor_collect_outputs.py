"""What the collect hooks of other users wrote goes to the agent's user, which the outputs are read
as, with the way there. That happens once nothing of that user runs, and not for what is behind a
link.

The sandboxes are stand-ins, as in test_harbor_collect.py.
"""

from __future__ import annotations

import shlex
import subprocess
from pathlib import Path

import pytest

from deepgym import DeepGym
from deepgym.harbor import HarborEnvironment
from deepgym.harbor.collect import _given_back
from deepgym.sandboxes import ExecResult
from tests.harbor_folder_support import FOLDER, PACKS, RUNS, failing, graded
from tests.test_harbor_collect import AGENT, BUILDER, WORKS, hooks, left
from tests.test_harbor_isolation import _index, _inner
from tests.test_harbor_snapshot import Service, snapshot_service  # noqa: F401
from tests.test_harbor_task_config import task_folder

# Before the user whose processes have to be gone.
ENDED = 'verify_empty'
TASK = """
artifacts = ["/out/dump.sql"]
[environment]
docker_image = "fixture"
workdir = "/app"
[agent]
user = "builder"
[[verifier.collect]]
command = "dump"
user = "root"
"""


@pytest.mark.parametrize(('strict', 'user'), [('1', AGENT), ('0', BUILDER)])
def test_what_the_agent_left_running_ends_after_the_last_hook(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    service: Service,  # noqa: F811
    strict: str,
    user: str,
) -> None:
    """The hooks can ask its servers, and the outputs change hands without them. In strict mode the
    agent has an account that DeepGym makes, else the one of the task."""
    monkeypatch.setenv('DEEPGYM_HARBOR_STRICT', strict)
    box = service.agent
    box.answers += left(WORKS).answers
    env = HarborEnvironment.from_dir(task_folder(tmp_path, TASK))

    env.run_agent_phase(DeepGym(mode='e2b'), 'true')

    script, ended, given = (_index(box, x) for x in ('agent.sh', f'{ENDED} {user}', 'chown -hR'))
    assert script < _index(box, RUNS) < ended < given < _index(box, PACKS)
    assert not any('kill -9' in c or 'control.py stop' in c for c in box.commands[script:ended])
    giving = _inner(shlex.split(box.commands[given])[-1])
    assert giving == _given_back(int(user), [FOLDER, '/out/dump.sql'])


def test_a_run_whose_agent_does_not_end_scores_zero(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    survived = ExecResult(1, 'Agent process survived its stop')
    box = failing(left(WORKS), f'{ENDED} {AGENT}', survived)
    result, _ = graded(local_dg, monkeypatch, box, hooks({'command': 'dump'}))
    assert result.score == 0 and result.has_verdict
    assert 'survived its stop' in result.output
    assert not any('chown -hR' in command or PACKS in command for command in box.commands)


def test_the_agents_user_gets_what_no_link_leads_to_and_the_way_there(tmp_path: Path) -> None:
    """A real shell runs it here, with stand-ins for chown and chmod."""
    top = tmp_path.resolve()
    commands = top / 'bin'
    commands.mkdir()
    for name in ('chown', 'chmod'):
        (commands / name).write_text(f'#!/bin/sh\nprintf "%s|" {name} "$@" >> {commands}/said\n')
        (commands / name).chmod(0o755)
    (top / "it's here" / 'below').mkdir(parents=True)
    (top / 'link').symlink_to("it's here")
    given = ["it's here", "it's here/a file", "it's here/below/x", 'link', '/at-the-top']
    paths = [str(top / name) for name in ('link/a file', 'link/below/x', *given)]

    path = f'{commands}:/usr/bin:/bin'
    subprocess.run(['/bin/sh', '-c', _given_back(997, paths)], env={'PATH': path}, timeout=60)

    expected = []
    for output in (top / name for name in given):
        opened = [f'chmod|a+x|{folder}|' for folder in list(output.parents)[:-1]]
        expected += [f'chown|-hR|997|{output}|', *opened]
    assert (commands / 'said').read_text(encoding='utf-8') == ''.join(expected)
