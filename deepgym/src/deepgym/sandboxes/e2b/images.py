"""Build Harbor images in E2B and reuse ready templates by content digest."""

from __future__ import annotations

import base64
import hashlib
import re
import threading
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

import httpx

from deepgym.exceptions import IncompatibleTaskError, SandboxError
from deepgym.sandboxes.cli import context_digest
from deepgym.sandboxes.protocol import Sandbox, SandboxResources

if TYPE_CHECKING:
    from e2b import TemplateClass

# Only contact known public registries from the host. A task can give E2B a digest
# from another registry without sending the host to a task-controlled URL.
_REGISTRIES = {
    'docker.io': ('registry-1.docker.io', 'auth.docker.io', 'registry.docker.io'),
    'ghcr.io': ('ghcr.io', 'ghcr.io', 'ghcr.io'),
}
_ACCEPT = ', '.join(
    (
        'application/vnd.oci.image.index.v1+json',
        'application/vnd.oci.image.manifest.v1+json',
        'application/vnd.docker.distribution.manifest.list.v2+json',
        'application/vnd.docker.distribution.manifest.v2+json',
    )
)
_SHA256 = re.compile('sha256:[a-f0-9]{64}')
# Change when the steps applied to the same image or build context change.
_RECIPE_VERSION = 1
_RESOURCE_LIMIT = re.compile(
    r"(?:CPU count|Memory) (?:can't be higher than|must be at most) \d+|plan limit is \d+ vCPU",
    re.I,
)
_FROM = re.compile(r'^[ \t]*FROM[ \t]+(?:--platform=linux/amd64[ \t]+)?(\S+)', re.I | re.M)


def _manifest(client: httpx.Client, reference: str) -> tuple[str, dict]:
    """Fetch a manifest or index, checking every digest the registry supplies."""
    response = client.get(f'manifests/{reference}', headers={'Accept': _ACCEPT})
    response.raise_for_status()
    digest = 'sha256:' + hashlib.sha256(response.content).hexdigest()
    if reference.startswith('sha256:') and digest != reference:
        raise SandboxError('Registry manifest did not match the requested digest')
    if response.headers.get('Docker-Content-Digest', digest) != digest:
        raise SandboxError('Registry manifest did not match its digest header')
    return digest, response.json()


def _platform_manifest(client: httpx.Client, reference: str) -> tuple[str, dict]:
    """Select the linux/amd64 entry when the reference names an image index."""
    digest, manifest = _manifest(client, reference)
    if 'manifests' not in manifest:
        return digest, manifest
    for entry in manifest['manifests']:
        platform = entry.get('platform', {})
        if platform.get('os') == 'linux' and platform.get('architecture') == 'amd64':
            if _SHA256.fullmatch(entry['digest']):
                return _manifest(client, entry['digest'])
    raise IncompatibleTaskError('E2B needs a linux/amd64 image')


def _workdir(client: httpx.Client, config: str) -> str:
    """Read the working directory from the verified image configuration."""
    if not _SHA256.fullmatch(config):
        raise SandboxError('Invalid image configuration digest')
    blob = client.get(f'blobs/{config}', follow_redirects=True)
    blob.raise_for_status()
    if 'sha256:' + hashlib.sha256(blob.content).hexdigest() != config:
        raise SandboxError('Registry image configuration did not match its digest')
    settings = blob.json()
    if (settings['os'], settings['architecture']) != ('linux', 'amd64'):
        raise IncompatibleTaskError('E2B needs a linux/amd64 image')
    return settings['config'].get('WorkingDir') or '/'


def _resolve(image: str, *, workdir: bool) -> tuple[str, str | None]:
    """Pin a public image and, for a prebuilt image, recover its Docker WORKDIR."""
    name, separator, digest = image.partition('@')
    if separator and not _SHA256.fullmatch(digest):
        raise IncompatibleTaskError('An image digest must use sha256')
    host, slash, repo = name.partition('/')
    if not slash or ('.' not in host and ':' not in host and host != 'localhost'):
        host, repo = 'docker.io', name
    if host not in _REGISTRIES:
        if digest:
            return image, None
        raise IncompatibleTaskError('Pin images outside Docker Hub and GHCR with @sha256')
    repo, _, tag = repo.partition(':')
    if not re.fullmatch(r'[a-z0-9][a-z0-9._-]*(/[a-z0-9][a-z0-9._-]*)*', repo) or (
        tag and not re.fullmatch(r'[\w][\w.-]*', tag, re.ASCII)
    ):
        raise IncompatibleTaskError('Invalid registry image name or tag')
    if host == 'docker.io' and '/' not in repo:
        repo = 'library/' + repo
    registry, auth, service = _REGISTRIES[host]
    try:
        with httpx.Client(base_url=f'https://{registry}/v2/{repo}/') as client:
            token = client.get(
                f'https://{auth}/token',
                params={'service': service, 'scope': f'repository:{repo}:pull'},
            )
            token.raise_for_status()
            client.headers['Authorization'] = 'Bearer ' + token.json()['token']
            digest, manifest = _platform_manifest(client, digest or tag or 'latest')
            directory = _workdir(client, manifest['config']['digest']) if workdir else None
            return f'{host}/{repo}@{digest}', directory
    except (httpx.HTTPError, KeyError, ValueError) as exc:
        raise SandboxError(f'Could not resolve public image {image} for E2B') from exc


@cache
def _build_lock(name: str) -> threading.Lock:
    """Coalesce concurrent runs of one image without serializing unrelated builds."""
    return threading.Lock()


def _build(
    template: TemplateClass, digest: str, resources: SandboxResources = SandboxResources()
) -> str:
    """Only a ready default build can start a sandbox, even if the tag exists."""
    from e2b import BuildException, SandboxException, Template

    cpus, memory = resources.cpus, resources.memory_mb
    if cpus is not None and cpus > 1:
        cpus += cpus % 2
    if memory is not None:
        memory += memory % 2
    digest = f'{_RECIPE_VERSION}\0{digest}\0{cpus}\0{memory}'
    key = base64.b32encode(hashlib.sha256(digest.encode()).digest()).decode().rstrip('=')
    name = 'deepgym-' + key.lower()
    with _build_lock(name):
        # Older SDKs cannot attest readiness. Rebuild instead of trusting their tags.
        if hasattr(Template, 'get_info') and Template.exists(name):
            if Template.get_info(name).default_build is not None:
                return name
        try:
            Template.build(template, name, cpu_count=cpus, memory_mb=memory)
        except (BuildException, SandboxException) as exc:
            message = f'E2B build requested {resources}: {exc}'
            if _RESOURCE_LIMIT.search(str(exc)):
                raise IncompatibleTaskError(message) from exc
            raise SandboxError(message) from exc
    return name


def image_template(image: str, resources: SandboxResources = SandboxResources()) -> str:
    """Build a registry image in E2B with the same default working directory."""
    from e2b import Template

    pinned, workdir = _resolve(image, workdir=True)
    template = Template().from_image(pinned)
    if workdir:
        template.set_workdir(workdir)
    return _build(template, pinned.split('@')[1], resources)


def _instruction_text(source: str) -> str:
    """Keep instruction offsets while ignoring continuations and heredoc contents."""
    # Join continued lines without changing the offsets used to pin the FROM image.
    joined = source.replace('\\\n', '  ')
    lines = iter(joined.splitlines(keepends=True))
    headers = []
    for line in lines:
        headers.append(line)
        if not re.match(r'^\s*(?:RUN|COPY|ADD)\s', line, re.I):
            continue
        for match in re.finditer(r"""(?<!<)<<(-?)[ \t]*(['"]?)([\w.-]+)\2""", line):
            for body in lines:
                headers.append(' ' * (len(body) - 1) + '\n')
                end = body.lstrip('\t') if match[1] else body
                if end.rstrip('\n') == match[3]:
                    break
    return ''.join(headers)


def build_context(context: Path, resources: SandboxResources = SandboxResources()) -> str:
    """Build a single-stage Dockerfile using only this task's validated context."""
    from e2b import Template

    source = (context / 'Dockerfile').read_text(encoding='utf-8')
    stages = list(_FROM.finditer(_instruction_text(source)))
    if len(stages) != 1 or stages[0][1].startswith('--'):
        raise IncompatibleTaskError('E2B needs one Dockerfile FROM with a linux/amd64 image')
    stage = stages[0]
    pinned, _ = _resolve(stage[1], workdir=False)
    definition = source[: stage.start(1)] + pinned + source[stage.end(1) :]
    template = Template(file_context_path=context).from_dockerfile(definition)
    return _build(template, f'{pinned}\0{context_digest(context)}', resources)


def check_allocation(box: Sandbox, requested: SandboxResources) -> None:
    """Refuse an undersized sandbox before setup or grading and release it on any error."""
    if requested == SandboxResources():
        return
    try:
        from e2b import Sandbox as Client

        info = Client.get_info(box.id)
        if (requested.cpus is not None and info.cpu_count < requested.cpus) or (
            requested.memory_mb is not None and info.memory_mb < requested.memory_mb
        ):
            available = SandboxResources(info.cpu_count, info.memory_mb)
            raise IncompatibleTaskError(f'E2B requested {requested}, available {available}')
    except BaseException:
        box.delete()
        raise
