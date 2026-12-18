"""Build synthetic Harbor tasks against a stand-in registry and E2B template service."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from deepgym import DeepGym
from deepgym.exceptions import IncompatibleTaskError, SandboxError
from deepgym.harbor import HarborEnvironment
from deepgym.sandboxes import build_image
from tests.e2b_image_support import Registry, Template, new_process, stub_registry  # noqa: F401
from tests.test_harbor_isolation import _FakeClient
from tests.test_harbor_task_config import task_folder
from tests.test_sandboxes import FakeSandbox


def test_prebuilt_image_pins_digest_and_preserves_workdir(
    tmp_path: Path, registry: Registry, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = task_folder(
        tmp_path, 'artifacts=["output"]\n[environment]\ndocker_image="python:stable"'
    )
    env = HarborEnvironment.from_dir(folder)
    boxes = _FakeClient()
    client = DeepGym(mode='e2b')
    monkeypatch.setattr(client, 'open_sandbox', boxes.open_sandbox)
    assert client.run(env, 'true').passed
    (name,) = Template.builds
    template = Template.builds[name]
    assert template.image == 'docker.io/library/python@' + registry.digest
    assert template.workdir == '/app'
    assert client.run(env, 'true').passed
    assert boxes.images == [name] * 4 and len(Template.builds) == 1
    registry.workdir = '/other'
    new_process()  # a process keeps the digest it resolved; the next one sees the new image
    assert client.run(env, 'true').passed
    assert len(Template.builds) == 2 and boxes.images[-1] != name
    assert all(box.deleted for box in boxes.boxes)


def test_build_uses_its_context_and_pins_the_base_image(
    tmp_path: Path, registry: Registry, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_folder(tmp_path, '[verifier]\nenvironment_mode="separate"')
    for sub in ('environment', 'tests'):
        folder = tmp_path / sub
        folder.mkdir(exist_ok=True)
        (folder / 'Dockerfile').write_text('FROM python:stable\nCOPY input /app/input\n')
        (folder / 'input').write_text(sub)
    env = HarborEnvironment.from_dir(tmp_path)
    client = DeepGym(mode='e2b')
    boxes = _FakeClient()
    monkeypatch.setattr(client, 'open_sandbox', boxes.open_sandbox)
    assert client.run(env, 'true').passed
    agent, grader = boxes.images
    assert agent and grader and agent != grader
    assert Template.builds[agent].context == (tmp_path / 'environment').resolve()
    assert Template.builds[grader].context == (tmp_path / 'tests').resolve()
    assert registry.digest in Template.builds[agent].definition
    context = env.harbor_task.build_context
    assert build_image('e2b', context) == agent
    (context / 'input').write_text('changed')
    changed = build_image('e2b', context)
    assert changed != agent
    registry.workdir = '/another'
    new_process()
    assert build_image('e2b', context) not in (changed, agent)


@pytest.mark.parametrize('corrupt', ['config', 'manifest', 'platform'])
def test_unverified_or_missing_image_stops_before_allocation(
    tmp_path: Path, registry: Registry, corrupt: str
) -> None:
    registry.corrupt = corrupt
    if corrupt == 'platform':
        registry.platform = 'arm64'
    env = HarborEnvironment.from_dir(
        task_folder(tmp_path, 'artifacts=["output"]\n[environment]\ndocker_image="python:stable"')
    )
    with pytest.raises((SandboxError, IncompatibleTaskError)):
        DeepGym(mode='e2b').run(env, '')
    assert not Template.builds


def test_only_pinned_other_registries_and_single_stage_dockerfiles(
    tmp_path: Path, registry: Registry
) -> None:
    dockerfile = tmp_path / 'Dockerfile'
    for content in ('FROM registry.example/test:latest', 'FROM python:stable\nFROM python:stable'):
        dockerfile.write_text(content)
        with pytest.raises(IncompatibleTaskError):
            build_image('e2b', tmp_path)
    dockerfile.write_text('FROM registry.example/test@sha256:' + 'a' * 64)
    assert build_image('e2b', tmp_path) in Template.builds


def test_task_resources_follow_each_phase_and_distinguish_cached_builds(
    tmp_path: Path, registry: Registry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One digest with different phase requirements must yield two ready builds."""
    config = (
        'artifacts=["output"]\n[environment]\ndocker_image="python:stable"\n'
        'cpus=1\nmemory_mb=2048\n'
        '[verifier.environment]\ndocker_image="python:stable"\ncpus=2\nmemory_mb=4096'
    )
    task = HarborEnvironment.from_dir(task_folder(tmp_path, config))
    boxes = _FakeClient()
    client = DeepGym(mode='e2b')
    monkeypatch.setattr(client, 'open_sandbox', boxes.open_sandbox)
    assert client.run(task, 'true').passed
    first, second = boxes.images
    assert first and second and first != second
    assert Template.builds[first].size == (1, 2048)
    assert Template.builds[second].size == (2, 4096)
    assert client.run(task, 'true').passed
    assert boxes.images == [first, second, first, second]
    assert len(Template.builds) == 2


def test_dockerfile_receives_declared_memory(
    tmp_path: Path, registry: Registry, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_folder(tmp_path, 'artifacts=["output"]\n[environment]\nmemory_mb=4096')
    context = tmp_path / 'environment'
    context.mkdir()
    (context / 'Dockerfile').write_text('FROM python:stable\nWORKDIR /app\n')
    boxes = _FakeClient()
    client = DeepGym(mode='e2b')
    monkeypatch.setattr(client, 'open_sandbox', boxes.open_sandbox)
    assert client.run(HarborEnvironment.from_dir(tmp_path), 'true').passed
    (built,) = Template.builds.values()
    assert built.size == (None, 4096)


@pytest.mark.parametrize(('cpu', 'ram'), [(1, 4096), (2, 1024)])
def test_refuse_less_than_requested_before_solving(
    tmp_path: Path, registry: Registry, monkeypatch: pytest.MonkeyPatch, cpu: int, ram: int
) -> None:
    config = '[environment]\ndocker_image="python:stable"\ncpus=2\nmemory_mb=4096'
    task = HarborEnvironment.from_dir(task_folder(tmp_path, config))
    boxes = _FakeClient()
    client = DeepGym(mode='e2b')
    monkeypatch.setattr(client, 'open_sandbox', boxes.open_sandbox)
    monkeypatch.setattr(
        sys.modules['e2b'].Sandbox,
        'get_info',
        lambda sid: SimpleNamespace(cpu_count=cpu, memory_mb=ram),
    )
    message = f'requested 2 vCPU, 4096 MiB, available {cpu} vCPU, {ram} MiB'
    with pytest.raises(IncompatibleTaskError, match=message):
        client.run(task, 'true')
    (box,) = boxes.boxes
    assert box.deleted and not box.commands and not box.uploads


def test_plan_refusal_preserves_requested_and_available_sizes(
    tmp_path: Path, registry: Registry, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = '[environment]\ndocker_image="python:stable"\ncpus=4\nmemory_mb=8192'
    task = HarborEnvironment.from_dir(task_folder(tmp_path, config))
    boxes = _FakeClient()
    client = DeepGym(mode='e2b')
    monkeypatch.setattr(client, 'open_sandbox', boxes.open_sandbox)

    def refuse(*args: object, **options: object) -> None:
        raise sys.modules['e2b'].BuildException('plan limit is 2 vCPU, 4096 MiB')

    monkeypatch.setattr(Template, 'build', refuse)
    with pytest.raises(
        IncompatibleTaskError, match='requested 4 vCPU, 8192 MiB: plan limit is 2 vCPU, 4096 MiB'
    ):
        client.run(task, 'true')
    assert not boxes.boxes


def test_verifier_can_resize_the_agent_image_without_another_source(
    tmp_path: Path, registry: Registry, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = (
        'artifacts=["output"]\n[environment]\ndocker_image="python:stable"\n'
        'cpus=1\nmemory_mb=2048\n[verifier.environment]\nmemory_mb=4096'
    )
    task = HarborEnvironment.from_dir(task_folder(tmp_path, config))
    boxes = _FakeClient()
    client = DeepGym(mode='e2b')
    monkeypatch.setattr(client, 'open_sandbox', boxes.open_sandbox)
    assert client.run(task, 'true').passed
    assert [Template.builds[name].size for name in boxes.images] == [(1, 2048), (1, 4096)]


def test_cli_build_extends_the_pinned_image_without_changing_it(registry: Registry) -> None:
    from deepgym.agents import cli_install_command
    from deepgym.sandboxes.e2b.images import cli_template, image_template
    from deepgym.sandboxes.protocol import SandboxResources

    base, user = image_template('python:stable')
    assert user == 'root'
    cli = cli_template(base)
    assert cli != base and cli_template(base) == cli
    assert Template.builds[cli].base == base
    sized = cli_template(base, SandboxResources(1, 4096))
    assert sized != cli and Template.builds[sized].size == (1, 4096)
    command, user = Template.builds[cli].setup
    assert user == 'root' and cli_install_command() in command
    assert image_template('python:stable')[0] == base
    registry.workdir = '/changed'
    new_process()
    assert cli_template(image_template('python:stable')[0]) != cli


def test_variable_user_is_unknown(tmp_path: Path, registry: Registry) -> None:
    folder = task_folder(tmp_path, '[environment]\nworkdir="/app"')
    context = folder / 'environment'
    context.mkdir()
    (context / 'Dockerfile').write_text('FROM python:stable\nUSER app\nUSER $VAR\n')
    env = HarborEnvironment.from_dir(folder)
    with pytest.raises(IncompatibleTaskError, match='Unknown image USER'):
        env.phases(DeepGym(mode='e2b'))


@pytest.mark.parametrize('dockerfile', [False, True])
@pytest.mark.parametrize('strict', [False, True])
def test_image_account_survives_template_resolution(
    tmp_path: Path,
    registry: Registry,
    monkeypatch: pytest.MonkeyPatch,
    dockerfile: bool,
    strict: bool,
) -> None:
    registry.user = 'builder'
    config = 'artifacts=["output"]\n[environment]\nworkdir="/app"\nallow_internet=true\n'
    if dockerfile:
        folder = tmp_path / 'environment'
        folder.mkdir()
        (folder / 'Dockerfile').write_text('FROM python:stable\nUSER builduser:staff\n')
    else:
        config += 'docker_image="python:stable"'
    env = HarborEnvironment.from_dir(task_folder(tmp_path, config))
    boxes = _FakeClient()

    def create(phase: HarborEnvironment, *, internet: bool = False) -> FakeSandbox:
        box = boxes.open_sandbox(phase)
        box.answers.append(('getent passwd', '1002:1003:/home/builduser'))
        return box

    client = DeepGym(mode='e2b', strict=strict)
    monkeypatch.setattr(client, 'open_sandbox', create)
    result = client.run(env, 'true')
    assert result.passed and result.metrics
    expect = 'builduser:staff' if dockerfile else 'builder'
    assert result.metrics['agent_user'] == ('dgagent' if strict else expect)
    assert result.metrics['agent_network'] is not strict
    execution = next(c for c in boxes.boxes[0].commands if '/agent.sh' in c)
    assert ('--reuid=997' if strict else '--reuid=1002 --regid=1003') in execution
