"""A Harbor task starts on E2B from what its image says, with no hand edits: the digest,
user and work directory come from the registry, sessions' tools and a root-only PATH are
added at build, and an image that can't be readied is refused before any sandbox."""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest

from deepgym import DeepGym
from deepgym.harbor import HarborEnvironment
from deepgym.sandboxes import build_image
from deepgym.sandboxes.registry import image_env, resolve_image
from tests.build_step_support import package_manager, run_step
from tests.e2b_image_support import ECR_IMAGE, Registry, Template, stub_registry  # noqa: F401
from tests.test_harbor_isolation import _FakeClient
from tests.test_harbor_task_config import task_folder


def test_public_ecr_gives_the_digest_user_and_work_directory(registry: Registry) -> None:
    assert resolve_image(ECR_IMAGE) == (
        f'public.ecr.aws/team/tasks@{registry.digest}',
        '/app',
        'root',
    )
    assert image_env(ECR_IMAGE) == registry.env


def test_a_task_on_public_ecr_runs_as_its_image_says(
    tmp_path: Path, registry: Registry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The image config names no user, so the agent is root, in the image's /app."""
    env = HarborEnvironment.from_dir(
        task_folder(tmp_path, f'artifacts=["output"]\n[environment]\ndocker_image="{ECR_IMAGE}"')
    )
    client = DeepGym(mode='e2b')
    boxes = _FakeClient()
    monkeypatch.setattr(client, 'open_sandbox', boxes.open_sandbox)
    result = client.run(env, 'true')
    assert result.passed and result.metrics['agent_user'] == 'root'
    (template,) = Template.builds.values()
    assert template.image == f'public.ecr.aws/team/tasks@{registry.digest}'
    assert template.workdir == '/app'


@pytest.mark.parametrize('source', ['registry image', 'image that is not looked up', 'Dockerfile'])
def test_every_task_image_gets_the_same_steps_last_as_root(
    tmp_path: Path, registry: Registry, source: str
) -> None:
    from deepgym.sandboxes.e2b.image_env import record
    from deepgym.sandboxes.e2b.images import image_template
    from deepgym.sandboxes.image_steps import SEAL, SESSION_TOOLS

    known = registry.env
    if source == 'registry image':
        name = image_template('python:stable')[0]
    elif source == 'image that is not looked up':
        name, known = image_template(f'quay.io/team/tasks@{registry.digest}')[0], ()
    else:
        (tmp_path / 'Dockerfile').write_text('FROM python:stable\nRUN make\n')
        name = build_image('e2b', tmp_path)
        assert Template.builds[name].definition.endswith('\nRUN make\n')
    steps = (record(known), SESSION_TOOLS, SEAL)
    assert Template.builds[name].steps == [(step, 'root') for step in steps]


def test_a_change_to_the_session_steps_builds_a_new_template(
    registry: Registry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A template built with other steps, such as every one built before they existed, is
    never reused."""
    from deepgym.sandboxes.e2b import images

    first = images.image_template('python:stable')[0]
    monkeypatch.setattr(images, '_SESSION_STEPS', (*images._SESSION_STEPS, 'true'))
    assert images.image_template('python:stable')[0] != first


def test_the_cli_template_installs_node_on_an_image_with_only_apk(
    tmp_path: Path, registry: Registry
) -> None:
    """As on Alpine: no npm and no apt-get, only apk. The CLI build's own setup, run
    against stand-ins, gets Node from apk and then the CLIs."""
    from deepgym.sandboxes.e2b.images import cli_template, image_template

    cli = cli_template(image_template('python:stable')[0])
    ((setup, user),) = Template.builds[cli].steps
    package_manager(tmp_path, 'apk', ('npm', 'claude', 'codex'))
    code, output, calls = run_step(setup, tmp_path)
    assert (code, user) == (0, 'root'), output
    assert calls == ['apk add --no-cache nodejs npm git ca-certificates']


def _refusing_build(reason: str) -> Callable[..., None]:
    """An E2B build whose step prints *reason* in the log, as a step that refuses does."""

    def build(
        template: Template, name: str, *, on_build_logs: Callable | None = None, **size: object
    ) -> None:
        if on_build_logs is not None:
            on_build_logs(SimpleNamespace(message=f'[stdout] {reason}'))
        raise sys.modules['e2b'].BuildException('failed to run command: exit status 1')

    return build


def test_an_image_a_step_refuses_stops_before_any_sandbox_with_its_reason(
    tmp_path: Path, registry: Registry, monkeypatch: pytest.MonkeyPatch
) -> None:
    from deepgym.sandboxes.image_steps import REFUSAL

    reason = f'{REFUSAL}it lacks python3, with no apt-get, apk, dnf or yum to install it'
    env = HarborEnvironment.from_dir(
        task_folder(tmp_path, '[environment]\ndocker_image="python:stable"')
    )
    client = DeepGym(mode='e2b')
    boxes = _FakeClient()
    monkeypatch.setattr(client, 'open_sandbox', boxes.open_sandbox)
    monkeypatch.setattr(Template, 'build', _refusing_build(reason))
    result = client.run_batch(env, ['true']).results[0]
    assert (result.error_type, result.has_verdict) == ('incompatible_task', False)
    assert reason in result.output
    assert not boxes.boxes
