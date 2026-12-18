"""Resolve a public Linux image and its execution defaults from a single manifest."""

import hashlib
import re

import httpx

from deepgym.exceptions import IncompatibleTaskError, SandboxError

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


def _defaults(client: httpx.Client, config: str) -> tuple[str, str]:
    """Read the working directory and user from the verified image configuration."""
    if not _SHA256.fullmatch(config):
        raise SandboxError('Invalid image configuration digest')
    blob = client.get(f'blobs/{config}', follow_redirects=True)
    blob.raise_for_status()
    if 'sha256:' + hashlib.sha256(blob.content).hexdigest() != config:
        raise SandboxError('Registry image configuration did not match its digest')
    settings = blob.json()
    if (settings['os'], settings['architecture']) != ('linux', 'amd64'):
        raise IncompatibleTaskError('E2B needs a linux/amd64 image')
    return settings['config'].get('WorkingDir') or '/', settings['config'].get('User') or 'root'


def resolve_image(image: str) -> tuple[str, str | None, str | None]:
    """Pin the image and read its WORKDIR and USER, if the registry is supported."""
    name, separator, digest = image.partition('@')
    if separator and not _SHA256.fullmatch(digest):
        raise IncompatibleTaskError('An image digest must use sha256')
    host, slash, repo = name.partition('/')
    if not slash or ('.' not in host and ':' not in host and host != 'localhost'):
        host, repo = 'docker.io', name
    if host not in _REGISTRIES:
        if digest:
            return image, None, None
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
    try:
        with httpx.Client(base_url=f'https://{registry}/v2/{repo}/') as client:
            token = client.get(
                token_url, params={'service': service, 'scope': f'repository:{repo}:pull'}
            )
            token.raise_for_status()
            client.headers['Authorization'] = 'Bearer ' + token.json()['token']
            digest, manifest = _platform_manifest(client, digest or tag or 'latest')
            directory, user = _defaults(client, manifest['config']['digest'])
            return f'{host}/{repo}@{digest}', directory, user
    except (httpx.HTTPError, KeyError, ValueError) as exc:
        raise SandboxError(f'Could not resolve public image {image} for E2B') from exc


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
