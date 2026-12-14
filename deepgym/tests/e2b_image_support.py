"""Build synthetic Harbor tasks against a stand-in registry and E2B template service."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from tests.test_sandboxes import provider_box


def _digest(data: bytes) -> str:
    return 'sha256:' + hashlib.sha256(data).hexdigest()


class Registry:
    """Serve an index, its platform manifest and the referenced image config."""

    workdir = '/app'
    platform = 'amd64'
    user = ''
    corrupt = ''

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.host == 'auth.docker.io':
            return httpx.Response(200, json={'token': 'anonymous'})
        assert request.url.host == 'registry-1.docker.io'
        assert request.url.path.startswith('/v2/library/python/')
        config = json.dumps(
            {
                'os': 'linux',
                'architecture': 'amd64',
                'config': {'WorkingDir': self.workdir, 'User': self.user},
            }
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

    def from_template(self, image: str) -> Template:
        self.base = image
        return self

    def run_cmd(self, command: str, user: str) -> Template:
        self.setup = (command, user)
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


@pytest.fixture(name='registry')
def stub_registry(monkeypatch: pytest.MonkeyPatch) -> Registry:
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
