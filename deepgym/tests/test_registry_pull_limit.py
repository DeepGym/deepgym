"""A screen of many attempts on one image asks the registry once. Each image reference is
resolved once per process, a tag's digest comes from a HEAD request, which Docker Hub
doesn't count as a pull, and manifests and configs are kept on disk by digest, checked on
every read. A registry's rate limit says what to do and gets no verdict."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from deepgym import DeepGym
from deepgym.exceptions import SandboxError, infrastructure_failure_kind
from deepgym.harbor import HarborEnvironment
from deepgym.sandboxes import manifest_cache
from deepgym.sandboxes.registry import resolve_image
from tests.e2b_image_support import ECR_IMAGE, Registry, new_process, stub_registry  # noqa: F401
from tests.test_harbor_isolation import _FakeClient
from tests.test_harbor_task_config import task_folder

IMAGE = 'python:stable'
ONE_RESOLUTION = {'token': 1, 'HEAD': 1, 'manifest': 2, 'blob': 1}
"""The requests resolving :data:`IMAGE` takes: its index and platform manifest, and config."""


def _requests(registry: Registry) -> dict[str, int]:
    """The requests so far by kind: token GETs, HEADs, manifest GETs and blob GETs."""
    kinds = dict.fromkeys(ONE_RESOLUTION, 0)
    for (method, path), count in registry.requests.items():
        if method == 'HEAD':
            kind = 'HEAD'
        else:
            kind = 'token' if 'token' in path else 'manifest' if '/manifests/' in path else 'blob'
        kinds[kind] += count
    return kinds


def test_a_screen_resolves_its_image_once_for_every_attempt(registry: Registry) -> None:
    """20 attempts, 10 at a time, cost one resolution. The registry answers slowly, so the
    first ten all ask while the first resolution is under way."""
    registry.delay = 0.05
    with ThreadPoolExecutor(10) as pool:
        resolved = set(pool.map(resolve_image, [IMAGE] * 20))
    assert resolved == {(f'docker.io/library/python@{registry.digest}', '/app', 'root')}
    assert _requests(registry) == ONE_RESOLUTION


def test_two_references_of_one_repository_keep_their_own_digests_in_one_process(
    registry: Registry,
) -> None:
    """A tag and a digest of one repository are each resolved on their own, and a tag that
    moves stays pinned for the rest of the process."""
    first = resolve_image(IMAGE)
    registry.workdir = '/other'  # the tag now names a new index
    moved = resolve_image('python@' + registry.digests['index'])
    assert moved == (f'docker.io/library/python@{registry.digest}', '/other', 'root')
    assert resolve_image(IMAGE) == first != moved


def test_a_new_process_reads_what_an_earlier_one_kept_with_no_manifest_get(
    registry: Registry,
) -> None:
    first = resolve_image(IMAGE)
    new_process()
    assert resolve_image(IMAGE) == first
    assert _requests(registry) == {'token': 2, 'HEAD': 2, 'manifest': 2, 'blob': 1}


def test_an_image_pinned_by_a_kept_digest_needs_no_registry(registry: Registry) -> None:
    pinned = resolve_image(IMAGE)
    new_process()
    asked = registry.requests.copy()
    assert resolve_image(pinned[0]) == pinned
    assert registry.requests == asked


@pytest.mark.parametrize('kind', ['index', 'manifest', 'config'])
def test_a_damaged_kept_file_is_refused_and_fetched_again(
    registry: Registry, manifest_cache_dir: Path, kind: str
) -> None:
    first = resolve_image(IMAGE)
    digest = registry.digests[kind]
    damaged = manifest_cache_dir / 'sha256' / digest.removeprefix('sha256:')
    damaged.write_bytes(b'{}')
    new_process()
    assert resolve_image(IMAGE) == first
    path = f'/v2/library/python/{"blobs" if kind == "config" else "manifests"}/{digest}'
    assert registry.requests['GET', path] == 2
    fetched = _requests(registry)
    assert fetched['manifest'] + fetched['blob'] == 4
    assert manifest_cache.digest(damaged.read_bytes()) == digest


@pytest.mark.parametrize(
    ('kind', 'kept'),
    [('index', set()), ('manifest', {'index'}), ('config', {'index', 'manifest'})],
)
def test_registry_content_that_does_not_match_its_digest_is_refused_and_not_kept(
    registry: Registry, manifest_cache_dir: Path, kind: str, kept: set[str]
) -> None:
    """The index the tag's HEAD names, its platform manifest and the config are each checked
    against their digest before they are kept."""
    registry.corrupt = kind
    digests = registry.digests
    with pytest.raises(SandboxError, match='does not match ' + digests[kind]):
        resolve_image(IMAGE)
    files = {path.name for path in manifest_cache_dir.glob('sha256/*')}
    assert files == {digests[name].removeprefix('sha256:') for name in kept}


@pytest.mark.parametrize('named', ['', 'sha256:../../../escaped'], ids=['none', 'not a digest'])
def test_a_tag_is_read_whole_where_head_names_no_digest(registry: Registry, named: str) -> None:
    """The tag's index is fetched by GET each process; what it leads to is kept."""
    registry.head_digest = named
    first = resolve_image(IMAGE)
    assert first == (f'docker.io/library/python@{registry.digest}', '/app', 'root')
    new_process()
    assert resolve_image(IMAGE) == first
    assert registry.requests['GET', '/v2/library/python/manifests/stable'] == 2
    assert _requests(registry) == {'token': 2, 'HEAD': 2, 'manifest': 3, 'blob': 1}


@pytest.mark.parametrize(
    ('image', 'host', 'advice'),
    [
        (IMAGE, 'registry-1.docker.io', 'Use a mirror such as '
         'public.ecr.aws/docker/library/python:stable, or pin the image by digest.'),
        ('python@{index}', 'registry-1.docker.io',
         'Use a mirror such as public.ecr.aws/docker/library/python.'),
        ('team/python:stable', 'registry-1.docker.io', 'Pin the image by digest.'),
        (ECR_IMAGE, 'public.ecr.aws', 'Pin the image by digest.'),
        ('public.ecr.aws/team/tasks@{manifest}', 'public.ecr.aws',
         'Try again once the limit resets.'),
    ],
    ids=['Docker Hub tag', 'Docker Hub digest', 'Docker Hub, not official', 'public ECR tag',
         'public ECR digest'],
)  # fmt: skip
def test_a_registry_rate_limit_says_what_to_do_and_gets_no_verdict(
    tmp_path: Path,
    registry: Registry,
    monkeypatch: pytest.MonkeyPatch,
    image: str,
    host: str,
    advice: str,
) -> None:
    registry.refuse = 429
    image = image.format_map(registry.digests)
    message = (
        f'Could not resolve public image {image} for E2B: {host} answered 429 Too Many'
        f' Requests, a registry rate limit. {advice}'
    )
    with pytest.raises(SandboxError) as refused:
        resolve_image(image)
    assert str(refused.value) == message
    assert infrastructure_failure_kind(refused.value) == 'HTTP 429'
    env = HarborEnvironment.from_dir(
        task_folder(tmp_path, f'[environment]\ndocker_image="{image}"')
    )
    client = DeepGym(mode='e2b')
    boxes = _FakeClient()
    monkeypatch.setattr(client, 'open_sandbox', boxes.open_sandbox)
    result = client.run_batch(env, ['true']).results[0]
    assert (result.error_type, result.has_verdict) == ('sandbox_error', False)
    assert message in result.output and not boxes.boxes
    registry.refuse = 0  # a failure is not kept: once the registry answers, it resolves
    assert resolve_image(image)[0].endswith(registry.digest)


def test_a_registry_that_fails_is_named_with_its_error(registry: Registry) -> None:
    registry.refuse = 503
    with pytest.raises(SandboxError) as refused:
        resolve_image(IMAGE)
    plain, _, cause = str(refused.value).partition(': ')
    assert plain == 'Could not resolve public image python:stable for E2B'
    assert '503 Service Unavailable' in cause
    assert infrastructure_failure_kind(refused.value) == 'HTTP 503'


def test_a_cache_folder_it_cannot_write_is_logged_and_resolution_goes_on(
    tmp_path: Path,
    registry: Registry,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    blocked = tmp_path / 'not-a-folder'
    blocked.write_text('')
    monkeypatch.setattr(manifest_cache, 'folder', lambda: blocked)
    with caplog.at_level(logging.WARNING, logger=manifest_cache.__name__):
        assert resolve_image(IMAGE)[0].endswith(registry.digest)
    assert len(caplog.records) == 3
    kept = f'Could not keep an image manifest or config in {blocked / "sha256"}: '
    assert all(r.message.startswith(kept) for r in caplog.records)
