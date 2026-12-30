"""The template name, readiness and size must match the build E2B can start."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from deepgym import DeepGym
from deepgym.exceptions import IncompatibleTaskError, SandboxError
from deepgym.harbor import HarborEnvironment
from deepgym.sandboxes import build_image
from deepgym.sandboxes.protocol import SandboxResources
from tests.e2b_image_support import Registry, Template, stub_registry  # noqa: F401
from tests.test_harbor_isolation import _FakeClient
from tests.test_harbor_task_config import task_folder

pytestmark = pytest.mark.usefixtures('registry')


def test_tag_without_a_ready_build_is_rebuilt() -> None:
    from deepgym.sandboxes.e2b.images import image_template

    Template.pending = 'error'
    assert Template.get_tags('alias')[0].tag == 'default'
    name, _ = image_template('python:stable')
    assert name in Template.builds
    assert image_template('python:stable')[0] == name


def test_recipe_version_partitions_the_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    from deepgym.sandboxes.e2b import images

    first = images.image_template('python:stable')
    monkeypatch.setattr(images, '_RECIPE_VERSION', 'next', raising=False)
    assert images.image_template('python:stable') != first


@pytest.mark.parametrize(
    ('cpu', 'memory', 'expected'),
    [
        (0.5, 1, (1, 2)),
        (1, 1024, (1, 1024)),
        (1.5, 1025, (2, 1026)),
        (2, 1024, (2, 1024)),
        (2.5, 2047, (4, 2048)),
        (3, 2048, (4, 2048)),
        (4, 2048, (4, 2048)),
        (7, 8191, (8, 8192)),
    ],
)
def test_build_rounds_up_to_e2b_units(
    tmp_path: Path, cpu: float, memory: int, expected: tuple[int, int]
) -> None:
    from deepgym.sandboxes.e2b.images import image_template

    env = HarborEnvironment.from_dir(
        task_folder(
            tmp_path, f'[environment]\ndocker_image="python:stable"\ncpus={cpu}\nmemory_mb={memory}'
        )
    )
    name, _ = image_template('python:stable', env.harbor_task.resources)
    assert Template.builds[name].size == expected
    assert image_template('python:stable', SandboxResources(*expected))[0] == name


@pytest.mark.parametrize(
    'refusal',
    [
        "400: CPU count can't be higher than 8",
        '400: CPU count must be at most 32',
        "400: Memory can't be higher than 8192 MiB",
    ],
)
def test_resource_limit_stops_before_any_sandbox(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, refusal: str
) -> None:
    config = '[environment]\ndocker_image="python:stable"\ncpus=64\nmemory_mb=16384'
    env = HarborEnvironment.from_dir(task_folder(tmp_path, config))
    client = DeepGym(mode='e2b')
    boxes = _FakeClient()
    monkeypatch.setattr(client, 'open_sandbox', boxes.open_sandbox)

    def reject(*args: object, **kwargs: object) -> None:
        raise sys.modules['e2b'].SandboxException(refusal)

    monkeypatch.setattr(Template, 'build', reject)
    result = client.run_batch(env, ['true']).results[0]
    assert result.error_type == 'incompatible_task' and not result.has_verdict
    assert refusal in result.output and '64 vCPU, 16384 MiB' in result.output
    assert not boxes.boxes


def test_unrelated_build_failure_is_still_a_sandbox_error(monkeypatch: pytest.MonkeyPatch) -> None:
    from deepgym.sandboxes.e2b.images import image_template

    def fail(*args: object, **kwargs: object) -> None:
        raise sys.modules['e2b'].BuildException('failed to run command: exit status 3')

    monkeypatch.setattr(Template, 'build', fail)
    with pytest.raises(SandboxError, match='exit status 3'):
        image_template('python:stable')


@pytest.mark.parametrize(
    'body',
    [
        "RUN <<'PY'\nfrom pathlib import Path\nPY\n",
        'COPY <<-EOF /app/file\nFROM python:other\n\tEOF\n',
        'RUN echo \\\nfrom /app\n',
    ],
)
def test_only_dockerfile_instructions_count_as_stages(tmp_path: Path, body: str) -> None:
    (tmp_path / 'Dockerfile').write_text('FROM python:stable\n' + body)
    name = build_image('e2b', tmp_path)
    header, _, rest = Template.builds[name].definition.partition('\n')
    assert header.startswith('FROM docker.io/library/python@sha256:')
    assert rest == body


def test_a_dockerfiles_variables_reach_its_template(
    tmp_path: Path, registry: Registry, caplog: pytest.LogCaptureFixture
) -> None:
    """With the values of the base image. The record leaves out what only ARG sets. A line that E2B
    can read otherwise than Docker is named once."""
    from deepgym.sandboxes.e2b.image_env import record

    registry.env = ('PATH=/usr/local/go/bin:/usr/bin',)
    literal = "ENV PROMPT='$HOME '"
    dockerfile = f'FROM python:stable\nARG V=3\nENV PATH=/opt/$V/bin:$PATH\n{literal}\nRUN make\n'
    (tmp_path / 'Dockerfile').write_text(dockerfile)

    template = Template.builds[build_image('e2b', tmp_path)]
    (tmp_path / 'more').touch()
    build_image('e2b', tmp_path)

    assert 'ENV PATH="/opt/3/bin:/usr/local/go/bin:/usr/bin"\n' in template.definition
    env = ['PATH=/opt/3/bin:/usr/local/go/bin:/usr/bin', 'PROMPT=$HOME ']
    assert template.steps[0] == (record(env, ['V']), 'root')
    assert len(Template.builds) == 2 and caplog.text.count(literal) == 1


def test_a_greeting_that_the_build_left_out_is_back_at_its_end(
    tmp_path: Path, registry: Registry
) -> None:
    from deepgym.sandboxes.e2b.image_env import record

    greets = "RUN echo 'echo Hello' > /etc/profile.d/hello.sh"
    (tmp_path / 'Dockerfile').write_text(f'FROM python:stable\n{greets}\n')

    template = Template.builds[build_image('e2b', tmp_path)]

    assert template.steps[0] == (record(registry.env, no_greeting=True), 'root')


def test_older_sdk_does_not_trust_tags(monkeypatch: pytest.MonkeyPatch) -> None:
    from deepgym.sandboxes.e2b.images import image_template

    monkeypatch.delattr(Template, 'get_info', raising=False)
    Template.pending = 'error'
    assert image_template('python:stable')[0] in Template.builds


def test_cpu_alone_separates_cached_templates() -> None:
    from deepgym.sandboxes.e2b.images import image_template

    one = image_template('python:stable', SandboxResources(1, 2048))
    two = image_template('python:stable', SandboxResources(2, 2048))
    assert one != two and len(Template.builds) == 2


def test_non_default_tag_is_not_a_ready_build(monkeypatch: pytest.MonkeyPatch) -> None:
    from deepgym.sandboxes.e2b.images import image_template

    Template.pending = 'error'
    monkeypatch.setattr(Template, 'get_tags', lambda name: [SimpleNamespace(tag='preview')])
    image_template('python:stable')
    assert len(Template.builds) == 1


def test_cache_lookup_and_build_share_the_same_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    from deepgym.sandboxes.e2b import images

    exists = Template.exists
    build = Template.build

    def lookup(name: str) -> bool:
        assert images._build_lock(name).locked()
        return exists(name)

    def checked_build(template: Template, name: str, **size: int | None) -> None:
        assert images._build_lock(name).locked()
        build(template, name, **size)

    monkeypatch.setattr(Template, 'exists', lookup)
    monkeypatch.setattr(Template, 'build', checked_build)
    images.image_template('python:stable')
    images.image_template('python:stable')


def test_link_target_changes_the_build_even_for_equal_bytes(tmp_path: Path) -> None:
    (tmp_path / 'Dockerfile').write_text('FROM python:stable\nCOPY input /app/input\n')
    for name in ('left', 'right'):
        (tmp_path / name).write_text('identical')
    link = tmp_path / 'input'
    link.symlink_to('left')
    first = build_image('e2b', tmp_path)
    link.unlink()
    link.symlink_to('right')
    assert build_image('e2b', tmp_path) != first


@pytest.mark.parametrize('verifier_dockerfile', [False, True])
def test_verifier_dockerfile_receives_its_own_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, verifier_dockerfile: bool
) -> None:
    config = (
        'artifacts=["output"]\n[environment]\ncpus=1\nmemory_mb=2048\n'
        '[verifier.environment]\ncpus=2\nmemory_mb=4096'
    )
    task_folder(tmp_path, config)
    context = tmp_path / 'environment'
    context.mkdir()
    (context / 'Dockerfile').write_text('FROM python:stable\n')
    if verifier_dockerfile:
        (tmp_path / 'tests/Dockerfile').write_text('FROM python:stable\n')
    client = DeepGym(mode='e2b')
    boxes = _FakeClient()
    monkeypatch.setattr(client, 'open_sandbox', boxes.open_sandbox)
    assert client.run(HarborEnvironment.from_dir(tmp_path), 'true').passed
    agent, grader = (Template.builds[name] for name in boxes.images)
    assert agent.size == (1, 2048) and grader.size == (2, 4096)
    assert grader.context == (tmp_path / 'tests' if verifier_dockerfile else context).resolve()


@pytest.mark.parametrize(
    ('declaration', 'sizes', 'wanted'),
    [
        ('memory_mb=4096', [(8, 1024)], 'default vCPU, 4096 MiB'),
        ('cpus=4', [(2, 8192)], '4 vCPU, default MiB'),
        (
            'cpus=1\nmemory_mb=2048\n[verifier.environment]\n'
            'docker_image="python:stable"\ncpus=2\nmemory_mb=4096',
            [(1, 2048), (2, 1024)],
            '2 vCPU, 4096 MiB',
        ),
    ],
)
def test_each_allocation_is_checked_before_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    declaration: str,
    sizes: list[tuple[int, int]],
    wanted: str,
) -> None:

    config = 'artifacts=["output"]\n[environment]\ndocker_image="python:stable"\n' + declaration
    env = HarborEnvironment.from_dir(task_folder(tmp_path, config))
    client = DeepGym(mode='e2b')
    boxes = _FakeClient()
    monkeypatch.setattr(client, 'open_sandbox', boxes.open_sandbox)

    def info(sid: str) -> SimpleNamespace:
        cpu, memory = sizes[int(sid.removeprefix('fake-'))]
        return SimpleNamespace(cpu_count=cpu, memory_mb=memory)

    monkeypatch.setattr(sys.modules['e2b'].Sandbox, 'get_info', info)
    cpu, memory = sizes[-1]
    message = f'requested {wanted}, available {cpu} vCPU, {memory} MiB'
    with pytest.raises(IncompatibleTaskError, match=message):
        client.run(env, 'true')
    assert len(boxes.boxes) == len(sizes) and all(b.deleted for b in boxes.boxes)
    assert not boxes.boxes[-1].commands and not boxes.boxes[-1].uploads


@pytest.mark.parametrize(
    ('config', 'dockerfile'),
    [
        ('[verifier]\nenvironment_mode="separate"', False),
        ('[verifier.environment]', False),
        ('', True),
    ],
)
def test_only_a_shared_image_can_use_a_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, config: str, dockerfile: bool
) -> None:
    task_folder(tmp_path, '[environment]\ndocker_image="fixture"\n' + config)
    if dockerfile:
        (tmp_path / 'tests/Dockerfile').write_text('FROM python:stable\n')
    env = HarborEnvironment.from_dir(tmp_path)
    client = DeepGym(mode='e2b')
    boxes = _FakeClient()
    monkeypatch.setattr(client, 'open_sandbox', boxes.open_sandbox)
    result = client.run(env, 'true')
    assert result.passed and result.metrics['grading_mode'] == 'workdir'
    assert 'snapshot_mode' not in result.metrics
    assert len(boxes.boxes) == 2 and all(b.deleted for b in boxes.boxes)
