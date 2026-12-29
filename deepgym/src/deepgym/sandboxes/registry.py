"""Resolve a public Linux image and its execution defaults from a single manifest.

Each image reference is resolved once per process, so every attempt of a screen uses the
same digest. A tag's digest comes from a HEAD request, which Docker Hub doesn't count as a
pull, and the manifests and config it leads to are read from :mod:`.manifest_cache` when
an earlier process kept them.
"""

import json
import os
import re
import threading
from typing import Literal

import httpx

from deepgym.exceptions import IncompatibleTaskError, ProviderUnavailableError, SandboxError
from deepgym.sandboxes import manifest_cache

# Only contact known public registries from the host. A task can give E2B a digest
# from another registry without sending the host to a task-controlled URL.
# Each is (API host, anonymous token URL, token service).
_REGISTRIES = {
    'docker.io': ('registry-1.docker.io', 'https://auth.docker.io/token', 'registry.docker.io'),
    'ghcr.io': ('ghcr.io', 'https://ghcr.io/token', 'ghcr.io'),
    # Its /token answers with a redirect to /token/.
    'public.ecr.aws': ('public.ecr.aws', 'https://public.ecr.aws/token/', 'public.ecr.aws'),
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

_Env = tuple[str, ...] | None
_resolved: dict[str, tuple[str, str | None, str | None, _Env]] = {}
_locks: dict[str, threading.Lock] = {}
if hasattr(os, 'register_at_fork'):  # A child has none of the threads that hold one now.
    os.register_at_fork(after_in_child=_locks.clear)


class _Repository:
    """One repository's manifests and blobs: by digest from :mod:`.manifest_cache` where it
    keeps them, otherwise from the registry, which gets an anonymous token only then."""

    def __init__(self, client: httpx.Client, token_url: str, params: dict[str, str]) -> None:
        self._client, self._token_url, self._params = client, token_url, params

    def _request(
        self, method: str, path: str, headers: dict[str, str], follow_redirects: bool = False
    ) -> httpx.Response:
        if 'Authorization' not in self._client.headers:
            token = self._client.get(self._token_url, params=self._params)
            token.raise_for_status()
            self._client.headers['Authorization'] = 'Bearer ' + token.json()['token']
        response = self._client.request(
            method, path, headers=headers, follow_redirects=follow_redirects
        )
        response.raise_for_status()
        return response

    def tagged(self, tag: str) -> tuple[str, bytes]:
        """The digest *tag* names, and its manifest. A HEAD request, which Docker Hub
        doesn't count as a pull, names the digest; from a registry that leaves it out, the
        tag's manifest itself is fetched."""
        head = self._request('HEAD', f'manifests/{tag}', {'Accept': _ACCEPT})
        named = head.headers.get('Docker-Content-Digest', '')
        if _SHA256.fullmatch(named):
            return named, self.content('manifests', named)
        response = self._request('GET', f'manifests/{tag}', {'Accept': _ACCEPT})
        digest = manifest_cache.digest(response.content)
        if response.headers.get('Docker-Content-Digest', digest) != digest:
            raise SandboxError('Registry manifest did not match its digest header')
        return digest, response.content

    def content(self, kind: Literal['manifests', 'blobs'], digest: str) -> bytes:
        """The manifest or blob *digest* names, which the caller has checked is ``sha256:``
        and 64 hex digits: the copy kept on disk, or else the registry's, checked against
        *digest* and kept."""
        kept = manifest_cache.read(digest)
        if kept is not None:
            return kept
        manifest = kind == 'manifests'
        headers = {'Accept': _ACCEPT} if manifest else {}
        response = self._request('GET', f'{kind}/{digest}', headers, follow_redirects=not manifest)
        if manifest_cache.digest(response.content) != digest:
            raise SandboxError(f'The registry sent content that does not match {digest}')
        manifest_cache.write(response.content)
        return response.content


def _manifest(source: _Repository, reference: str) -> tuple[str, dict]:
    """Read a manifest or index by its digest, or by the digest its tag names."""
    if reference.startswith('sha256:'):
        content = source.content('manifests', reference)
    else:
        reference, content = source.tagged(reference)
    return reference, json.loads(content)


def _platform_manifest(source: _Repository, reference: str) -> tuple[str, dict]:
    """Select the linux/amd64 entry when the reference names an image index."""
    digest, manifest = _manifest(source, reference)
    if 'manifests' not in manifest:
        return digest, manifest
    for entry in manifest['manifests']:
        platform = entry.get('platform', {})
        if platform.get('os') == 'linux' and platform.get('architecture') == 'amd64':
            if _SHA256.fullmatch(entry['digest']):
                return _manifest(source, entry['digest'])
    raise IncompatibleTaskError('E2B needs a linux/amd64 image')


def _defaults(source: _Repository, config: str) -> tuple[str, str, _Env]:
    """Read the working directory, user and variables from the verified image configuration."""
    if not _SHA256.fullmatch(config):
        raise SandboxError('Invalid image configuration digest')
    settings = json.loads(source.content('blobs', config))
    if (settings['os'], settings['architecture']) != ('linux', 'amd64'):
        raise IncompatibleTaskError('E2B needs a linux/amd64 image')
    said = settings['config']
    return said.get('WorkingDir') or '/', said.get('User') or 'root', tuple(said.get('Env') or ())


def _unresolved(image: str, exc: Exception, mirror: str | None, pinned: bool) -> str:
    """Why *image* could not be resolved and, for a registry's rate limit (429, as Docker
    Hub answers past its anonymous pull limit), what to do: use *mirror* where there is
    one, or pin the image, which needs no registry once its files are kept."""
    message = f'Could not resolve public image {image} for E2B'
    limited = isinstance(exc, httpx.HTTPStatusError) and (
        exc.response.status_code == httpx.codes.TOO_MANY_REQUESTS
    )
    if not limited:
        return message
    if mirror:
        advice = f'Use a mirror such as {mirror}{"" if pinned else ", or pin the image by digest"}.'
    else:
        advice = 'Try again once the limit resets.' if pinned else 'Pin the image by digest.'
    return (
        f'{message}: {exc.request.url.host} answered 429 Too Many Requests, a registry rate'
        f' limit. {advice}'
    )


_NO_PUBLIC_IMAGE = (401, 403, 404)
"""What a registry answers an anonymous pull of an image it has no public copy of: Docker
Hub 401 for a repository it does not have or keeps private, GHCR 403, either 404 for a
missing tag."""


def no_public_image(exc: BaseException) -> bool:
    """Return True if a registry this module reads answered with a status in
    ``_NO_PUBLIC_IMAGE``, anywhere along *exc*'s ``__cause__`` chain. The task names an
    image no one can pull, which is the task's to fix, though
    :func:`~deepgym.exceptions.is_infrastructure_failure` reads a 401 or 403 as our
    credentials refused."""
    hosts = {api for api, _, _ in _REGISTRIES.values()}
    while exc is not None:
        if isinstance(exc, httpx.HTTPStatusError) and exc.request.url.host in hosts:
            return exc.response.status_code in _NO_PUBLIC_IMAGE
        exc = exc.__cause__
    return False


def resolve_image(image: str) -> tuple[str, str | None, str | None]:
    """Pin the image and read its WORKDIR and USER, if the registry is supported.

    Each reference is resolved once per process: later calls, such as the other attempts
    of a screen, get the same digest without asking the registry again. A failure is not
    kept, so the next call tries again.
    """
    # dict.setdefault is atomic, so every caller for one image gets the same lock.
    with _locks.setdefault(image, threading.Lock()):
        if image not in _resolved:
            _resolved[image] = _resolve(image)
        return _resolved[image][:3]


def image_env(image: str) -> _Env:
    """What the image sets with ENV, NAME=VALUE each, or None if that is not known: its registry is
    not supported (see :func:`resolve_image`)."""
    resolve_image(image)
    return _resolved[image][3]


def _host_and_repo(name: str) -> tuple[str, str]:
    """The registry that the image *name* is in, Docker Hub unless it says, and the rest."""
    host, slash, repo = name.partition('/')
    if not slash or ('.' not in host and ':' not in host and host != 'localhost'):
        return 'docker.io', name
    return host, repo


def is_public(image: str) -> bool:
    """Whether *image* is in one of the registries this module reads, and not in one that the
    environment alone names."""
    return _host_and_repo(image.partition('@')[0])[0] in _REGISTRIES


def _resolve(image: str) -> tuple[str, str | None, str | None, _Env]:
    """Resolve *image* from its registry, or the copies kept on disk (see :func:`resolve_image`)."""
    name, separator, digest = image.partition('@')
    if separator and not _SHA256.fullmatch(digest):
        raise IncompatibleTaskError('An image digest must use sha256')
    host, repo = _host_and_repo(name)
    if host not in _REGISTRIES:
        if digest:
            return image, None, None, None
        raise IncompatibleTaskError(
            'Pin images outside Docker Hub, GHCR and public ECR with @sha256'
        )
    repo, _, tag = repo.partition(':')
    if not re.fullmatch(r'[a-z0-9][a-z0-9._-]*(/[a-z0-9][a-z0-9._-]*)*', repo) or (
        tag and not re.fullmatch(r'[\w][\w.-]*', tag, re.ASCII)
    ):
        raise IncompatibleTaskError('Invalid registry image name or tag')
    if host == 'docker.io' and '/' not in repo:
        repo = 'library/' + repo
    registry, token_url, service = _REGISTRIES[host]
    # Public ECR mirrors Docker Hub's official images, and this module reads it.
    mirror = None
    if host == 'docker.io' and repo.startswith('library/'):
        mirror = f'public.ecr.aws/docker/{repo}' + (f':{tag}' if tag else '')
    params = {'service': service, 'scope': f'repository:{repo}:pull'}
    try:
        with httpx.Client(base_url=f'https://{registry}/v2/{repo}/') as client:
            source = _Repository(client, token_url, params)
            pinned, manifest = _platform_manifest(source, digest or tag or 'latest')
            defaults = _defaults(source, manifest['config']['digest'])
            return f'{host}/{repo}@{pinned}', *defaults
    except (httpx.HTTPError, KeyError, ValueError) as exc:
        message = _unresolved(image, exc, mirror, bool(digest))
        answered = isinstance(exc, httpx.HTTPStatusError) and not exc.response.is_server_error
        if isinstance(exc, httpx.HTTPError) and not answered:
            said = str(exc) or type(exc).__name__
            raise ProviderUnavailableError(f'{message}: {said}') from exc
        raise SandboxError(message) from exc


def dockerfile_instructions(source: str) -> str:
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


def dockerfile_user(headers: str, inherited: str | None = None) -> str | None:
    """The final USER in a single-stage build, or the inherited account."""
    user = inherited
    for match in re.finditer(r'^[ \t]*USER[ \t]+(\S+)', headers, re.I | re.M):
        user = match[1] if '$' not in match[1] else None
    return user
