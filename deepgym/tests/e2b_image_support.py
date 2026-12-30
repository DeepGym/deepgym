"""Build synthetic Harbor tasks against a stand-in registry and E2B template service."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import Counter, namedtuple
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from deepgym.sandboxes import TRUSTED_PATH
from deepgym.sandboxes import registry as image_registry
from tests.test_sandboxes import provider_box


def _digest(data: bytes) -> str:
    return 'sha256:' + hashlib.sha256(data).hexdigest()


ECR_IMAGE = 'public.ecr.aws/team/tasks:task-1'
"""A tagged image on public ECR, which :class:`Registry` serves as public ECR does."""


def new_process() -> None:
    """Forget the images this process resolved, as a new process has resolved none; what
    DeepGym keeps on disk stays."""
    image_registry._resolved.clear()


class Registry:
    """Serve an index, its platform manifest and the referenced image config for Docker
    Hub's python and team/python images, and the manifest and config of :data:`ECR_IMAGE`
    as public ECR does: its token at /token/, the manifest itself for a tag, the config
    from a CDN. A HEAD request on a manifest names its digest, as these registries do.
    :attr:`requests` counts every request by method and path, and :attr:`digests` names
    what is served."""

    workdir = '/app'
    platform = 'amd64'
    user = ''
    env = (f'PATH={TRUSTED_PATH}', 'LANG=C.UTF-8')
    corrupt = ''
    head_digest = 'own'
    """What a HEAD request's Docker-Content-Digest says: 'own', '' for no header, or this."""
    refuse = 0
    """A status to answer manifest GETs with, such as 429 as Docker Hub does past its
    anonymous pull limit; 0 serves them."""
    delay = 0.0
    """Seconds every answer takes."""

    def __init__(self) -> None:
        self.requests: Counter[tuple[str, str]] = Counter()

    @property
    def bodies(self) -> dict[str, bytes]:
        """What is served now: the index, the platform manifest it names, and its config."""
        config = json.dumps(
            {
                'os': 'linux',
                'architecture': 'amd64',
                'config': {'WorkingDir': self.workdir, 'User': self.user, 'Env': self.env},
            }
        ).encode()
        manifest = json.dumps({'config': {'digest': _digest(config)}}).encode()
        digest = _digest(manifest)
        entry = {'platform': {'os': 'linux', 'architecture': self.platform}, 'digest': digest}
        index = json.dumps({'manifests': [entry]}).encode()
        return {'index': index, 'manifest': manifest, 'config': config}

    @property
    def digests(self) -> dict[str, str]:
        return {kind: _digest(body) for kind, body in self.bodies.items()}

    @property
    def digest(self) -> str:
        """The platform manifest's digest, which a resolved image is pinned to."""
        return self.digests['manifest']

    def __call__(self, request: httpx.Request) -> httpx.Response:
        host, path = request.url.host, request.url.path
        self.requests[request.method, path] += 1
        time.sleep(self.delay)
        if host == 'auth.docker.io' or (host, path) == ('public.ecr.aws', '/token/'):
            return httpx.Response(200, json={'token': 'anonymous'})
        if (host, path) == ('public.ecr.aws', '/token'):
            return httpx.Response(301, headers={'Location': '/token/'})
        bodies, digests = self.bodies, self.digests
        if host == 'cdn.example':
            assert path == '/' + digests['config']
            return httpx.Response(200, content=bodies['config'])
        repository = {
            'registry-1.docker.io': ('/v2/library/python/', '/v2/team/python/'),
            'public.ecr.aws': ('/v2/team/tasks/',),
        }
        assert path.startswith(repository[host])
        if '/manifests/' in path:
            reference = path.split('/manifests/')[-1]
            served = {'stable': 'index', 'task-1': 'manifest'}
            served |= {digests['index']: 'index', digests['manifest']: 'manifest'}
            assert reference in served, reference
            return self._manifest(request.method, served[reference], bodies[served[reference]])
        assert path.endswith('/blobs/' + digests['config'])
        if host == 'public.ecr.aws':
            cdn = 'https://cdn.example/' + digests['config']
            return httpx.Response(307, headers={'Location': cdn})
        return httpx.Response(200, content=b'{}' if self.corrupt == 'config' else bodies['config'])

    def _manifest(self, method: str, kind: str, body: bytes) -> httpx.Response:
        if method == 'HEAD':
            named = _digest(body) if self.head_digest == 'own' else self.head_digest
            return httpx.Response(200, headers={'Docker-Content-Digest': named} if named else {})
        if self.refuse:
            return httpx.Response(self.refuse)
        return httpx.Response(200, content=b'{}' if self.corrupt == kind else body)


class Template:
    builds: dict[str, Template]
    pending: str | None
    log: list[str]
    """What each build prints, line by line."""
    failure: Exception | None
    """What each build raises once it has printed :attr:`log`, if anything."""

    def __init__(self, file_context_path: Path | None = None) -> None:
        self.context = file_context_path
        self.workdir = ''
        self.steps: list[tuple[str, str]] = []

    def from_image(self, image: str) -> Template:
        self.image = image
        return self

    def from_template(self, image: str) -> Template:
        self.base = image
        return self

    def run_cmd(self, command: str, user: str) -> Template:
        self.steps.append((command, user))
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
        return SimpleNamespace(default_build=ready, template_id=f'id of {name}')

    @classmethod
    def get_build_status(cls, build: SimpleNamespace) -> SimpleNamespace:
        """Of one that failed. E2B wants the template's id here, not its name."""
        assert build.template_id.startswith('id of ') and cls.exists(build.name), 'the SDK raises'
        reason = SimpleNamespace(message='\n'.join(cls.log)) if cls.log else None
        return SimpleNamespace(reason=reason)

    @classmethod
    def list_builds(
        cls, name: str, *, statuses: list[str] | None = None, limit: int = 100
    ) -> SimpleNamespace:
        state = 'ready' if name in cls.builds else cls.pending
        builds = [SimpleNamespace(build_id=name, status=state)]
        found = builds[:limit] if statuses is None or state in statuses else []
        return SimpleNamespace(next_items=lambda: found)

    @classmethod
    def build(
        cls,
        template: Template,
        name: str,
        *,
        cpu_count: int | None = None,
        memory_mb: int | None = None,
        on_build_logs: Callable[[SimpleNamespace], None] | None = None,
    ) -> None:
        if on_build_logs is not None:
            for line in cls.log:
                on_build_logs(SimpleNamespace(message=line))
        if cls.failure is not None:
            raise cls.failure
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
    Template.builds, Template.pending, Template.log, Template.failure = {}, None, [], None
    monkeypatch.setattr(sdk, 'Template', Template, raising=False)
    build = namedtuple('BuildInfo', 'template_id build_id name alias')
    monkeypatch.setattr(sdk, 'BuildInfo', build, raising=False)
    return registry
