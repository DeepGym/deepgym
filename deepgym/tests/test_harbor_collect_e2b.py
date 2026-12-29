"""Collect hooks where the agent has the task's own account, and where its machine itself goes on
into grading: scripts on E2B, and Modal's part of the image's user."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from deepgym import DeepGym
from deepgym.harbor import HarborEnvironment
from deepgym.harbor.collect_runner import MARK
from deepgym.harbor.images import agent_image
from deepgym.sandboxes import ExecResult
from tests.harbor_folder_support import failing
from tests.test_harbor_collect import AGENT, BUILDER, WORKS, WRONG, account, calls, left
from tests.test_harbor_isolation import _index
from tests.test_harbor_snapshot import Service, snapshot_service  # noqa: F401
from tests.test_harbor_task_config import task_folder
from tests.test_sandboxes import provider_box

HOOK = '[[verifier.collect]]\ncommand = "dump"\n'
TEMPLATE = 'deepgym.sandboxes.e2b.images.image_template'  # what finds an image's USER on E2B


def _task(root: Path, more: str, image: str = 'fixture') -> HarborEnvironment:
    config = f'[environment]\ndocker_image = "{image}"\nworkdir = "/app"\n'
    return HarborEnvironment.from_dir(task_folder(root, config + more))


@pytest.mark.parametrize('provider', ['e2b', 'modal'])
@pytest.mark.parametrize(
    ('agents', 'expected'), [('', ['app', 'app', 'other']), ('me', ['me', 'app', 'other'])]
)
def test_a_hook_without_a_user_gets_the_images(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    agents: str,
    expected: list[str],
) -> None:
    provider_box(monkeypatch, 'e2b')  # a stand-in for its client
    for name, found in (
        (TEMPLATE, ('built', 'app')),
        ('deepgym.sandboxes.registry.resolve_image', ('built', None, 'app')),
    ):
        monkeypatch.setattr(name, lambda *args, found=found: found)
    config = f'{HOOK}{HOOK}user = "other"\n' + (f'[agent]\nuser = "{agents}"\n' if agents else '')
    dg = SimpleNamespace(backend=provider, strict=False)
    env = _task(tmp_path, config, image='team/tool:7')
    task = agent_image(env, dg).harbor_task  # type: ignore[arg-type]
    assert [task.agent_user, *(hook.user for hook in task.collect_hooks)] == expected


@pytest.mark.parametrize(
    ('strict', 'agents', 'hooks_user', 'ran_as'),
    [
        ('1', 'app', 'root', AGENT),  # strict: an account of DeepGym's own
        ('0', 'app', 'root', BUILDER),
        ('0', 'root', 'app', BUILDER),
        ('0', 'root', 'root', '0'),
        ('0', 'root', '0', '0'),  # root by its number
        ('0', 'root', None, BUILDER),  # the image's user
    ],
)
def test_on_the_graded_machine_a_hook_runs_as_an_agent_that_is_not_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    service: Service,
    strict: str,
    agents: str,
    hooks_user: str | None,
    ran_as: str,
) -> None:
    monkeypatch.setattr(TEMPLATE, lambda *args: ('fixture', 'app'))
    monkeypatch.setenv('DEEPGYM_HARBOR_STRICT', strict)
    service.strict = strict == '1'
    service.agent.answers += left(WRONG).answers
    more = f'[agent]\nuser = "{agents}"\n[verifier]\nnetwork_mode = "public"\n{HOOK}'
    more += f'user = "{hooks_user}"\n' if hooks_user else ''
    env = _task(tmp_path, more, image='team/tool:7')
    result = DeepGym(mode='e2b').run(env, 'true')
    assert result.passed and '`dump` ended with exit code 3' in result.stderr
    box = service.agent
    uid, variables = account(calls(box)[0])
    assert uid == ran_as and 'SUDO_UID' not in variables
    assert not any('chown -hR' in command for command in box.commands)
    assert _index(box, 'agent.sh') < _index(box, MARK)
    if service.strict:  # what the agent left running is there for the hook, and then stopped
        assert _index(box, MARK) < _index(box, 'control.py stop')


def test_the_agents_phase_alone_runs_a_hook_as_the_images_user(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, service: Service
) -> None:
    monkeypatch.setattr(TEMPLATE, lambda *args: ('fixture', 'app'))
    monkeypatch.setenv('DEEPGYM_HARBOR_STRICT', '0')
    service.agent.answers += left(WORKS).answers
    env = _task(tmp_path, f'[agent]\nuser = "root"\n{HOOK}', image='team/tool:7')
    env.run_agent_phase(DeepGym(mode='e2b'), 'true')
    assert account(calls(service.agent)[0])[0] == BUILDER


def test_nothing_is_graded_where_a_hook_may_still_run(tmp_path: Path, service: Service) -> None:
    failing(service.agent, MARK, ExecResult(1, 'could not end them'))
    result = DeepGym(mode='e2b').run(_task(tmp_path, HOOK), 'true')
    assert result.score == 0 and result.has_verdict and 'could not end them' in result.output
    assert result.metrics is not None and result.metrics['failure_phase'] == 'collect'
    assert 'snapshot' not in service.events
