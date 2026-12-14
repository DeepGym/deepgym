"""Build synthetic Harbor tasks against a stand-in registry and E2B template service."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from deepgym import DeepGym
from deepgym.exceptions import IncompatibleTaskError, SandboxError
from deepgym.harbor import HarborEnvironment
from deepgym.sandboxes import build_image
from tests.test_harbor_isolation import _FakeClient
from tests.test_harbor_task_config import task_folder
from tests.test_sandboxes import provider_box


def _digest(data: bytes) -> str:
    return 'sha256:' + hashlib.sha256(data).hexdigest()


class Registry:
    """Serve an index, its platform manifest and the referenced image config."""

    workdir = '/app'
    platform = 'amd64'
    corrupt = ''

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.host == 'auth.docker.io':
            return httpx.Response(200, json={'token': 'anonymous'})
        assert request.url.host == 'registry-1.docker.io'
        assert request.url.path.startswith('/v2/library/python/')
        config = json.dumps(
            {'os': 'linux', 'architecture': 'amd64', 'config': {'WorkingDir': self.workdir}}
        ).encode()
        manifest = json.dumps({'config': {'digest': _digest(config)}}).encode()
        self.digest = _digest(manifest)
        if request.url.path.endswith('/manifests/stable'):
            entry = {
                'platform': {'os': 'linux', 'architecture': self.platform},
                'digest': self.digest,
            }
            return httpx.Response(200, json={'manifests': [entry]})
        if request.url.path.endswith('/manifests/' + self.digest):
            return httpx.Response(200, content=b'{}' if self.corrupt == 'manifest' else manifest)
        assert request.url.path.endswith('/blobs/' + _digest(config))
        return httpx.Response(200, content=b'{}' if self.corrupt == 'config' else config)


class Template:
    builds: dict[str, Template]
    pending: str | None

    def __init__(self, file_context_path: Path | None = None) -> None:
        self.context = file_context_path
        self.workdir = ''

    def from_image(self, image: str) -> Template:
        self.image = image
        return self

    def set_workdir(self, workdir: str) -> Template:
        self.workdir = workdir
        return self

    def from_dockerfile(self, definition: str) -> Template:
        self.definition = definition
        return self

    @classmethod
    def exists(cls, name: str) -> bool:
        return cls.pending is not None or name in cls.builds

    @classmethod
    def get_tags(cls, name: str) -> list[SimpleNamespace]:
        return [SimpleNamespace(tag='default', build_id=name)] if cls.exists(name) else []

    @classmethod
    def get_info(cls, name: str) -> SimpleNamespace:
        ready = SimpleNamespace(build_id=name) if name in cls.builds else None
        return SimpleNamespace(default_build=ready, build_status=cls.pending or 'ready')

    @classmethod
    def build(
        cls,
        template: Template,
        name: str,
        *,
        cpu_count: int | None = None,
        memory_mb: int | None = None,
    ) -> None:
        template.size = (cpu_count, memory_mb)
        assert name not in cls.builds
        cls.builds[name] = template
        cls.pending = None


@pytest.fixture
def registry(monkeypatch: pytest.MonkeyPatch) -> Registry:
    registry = Registry()
    client = httpx.Client
    monkeypatch.setattr(
        httpx, 'Client', lambda **kw: client(transport=httpx.MockTransport(registry), **kw)
    )
    provider_box(monkeypatch, 'e2b')
    sdk = sys.modules['e2b']
    monkeypatch.setattr(
        sdk, 'BuildException', type('BuildException', (Exception,), {}), raising=False
    )
    monkeypatch.setattr(
        sdk.Sandbox,
        'get_info',
        lambda sid: SimpleNamespace(cpu_count=2, memory_mb=4096),
        raising=False,
    )
    Template.builds, Template.pending = {}, None
    monkeypatch.setattr(sys.modules['e2b'], 'Template', Template, raising=False)
    return registry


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
