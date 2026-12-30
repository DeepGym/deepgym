"""An image that holds back a package which E2B's own setup has to update. E2B can't build it."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

from deepgym import DeepGym
from deepgym.exceptions import IncompatibleTaskError, SandboxError
from deepgym.harbor import HarborEnvironment
from deepgym.sandboxes.protocol import SandboxResources
from tests.e2b_image_support import Registry, Template, stub_registry  # noqa: F401
from tests.test_harbor_task_config import task_folder

_SETUP = 'error waiting for provisioning sandbox: exit status: 1; provisioning output tail:\n'
_APT = 'E: Held packages were changed and -y was used without --allow-change-held-packages.'
_HELD = f'{_SETUP}Reading package lists...\n{_APT}'


@pytest.fixture
def asked(monkeypatch: pytest.MonkeyPatch, registry: Registry) -> list[str]:
    """The templates that E2B was asked to build. It says :attr:`Template.log` of each and fails."""
    from deepgym.sandboxes.e2b import builds

    names: list[str] = []

    def build(template: Template, name: str, **options: object) -> None:
        names.append(name)
        raise sys.modules['e2b'].BuildException('\n'.join(Template.log))

    monkeypatch.setattr(Template, 'build', build)
    monkeypatch.setattr(builds, '_held_back', set())
    return names


def test_a_held_package_is_a_plain_error_and_e2b_is_asked_once(
    asked: list[str], tmp_path: Path
) -> None:
    Template.log = [_HELD]
    env = HarborEnvironment.from_dir(
        task_folder(tmp_path, '[environment]\ndocker_image="python:stable"')
    )

    results = DeepGym(mode='e2b').run_batch(env, ['true'] * 4).results

    assert {(run.has_verdict, run.error_type) for run in results} == {(False, 'incompatible_task')}
    assert len({run.output for run in results}) == len(asked) == 1
    assert re.fullmatch(r".*showhold.*Dockerfile.*unhold.*mode='docker'", results[0].output)


def test_only_the_template_that_failed_is_refused(asked: list[str]) -> None:
    from deepgym.sandboxes.e2b.images import image_template

    Template.log = [_HELD]
    with pytest.raises(IncompatibleTaskError):
        image_template('python:stable')
    Template.log = ['what E2B says']
    with pytest.raises(SandboxError, match='what E2B says'):
        image_template('python:stable', SandboxResources(cpus=4))
    assert len(set(asked)) == 2


@pytest.mark.parametrize(
    'said',
    [
        pytest.param(f'{_SETUP}E: Failed to fetch http://a.b/c.deb  503', id='a mirror fails'),
        pytest.param(f'failed to run command: exit status 100\n{_APT}', id='a RUN line'),
    ],
)
def test_any_other_failure_is_tried_again(asked: list[str], said: str) -> None:
    from deepgym.sandboxes.e2b.images import image_template

    Template.log = [said]
    for _ in range(2):
        with pytest.raises(SandboxError, match=re.escape(said)):
            image_template('python:stable')
    assert len(asked) == 2


def test_a_build_of_another_process_does_not_help(
    asked: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from deepgym.sandboxes.e2b import images

    Template.log = [_HELD]
    monkeypatch.setattr(images, 'live', lambda name: {'of another process': 'building'})
    with pytest.raises(IncompatibleTaskError):
        images.image_template('python:stable')
    assert len(asked) == 1


def test_a_build_of_another_process_that_failed_so_is_enough(
    asked: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from deepgym.sandboxes.e2b import builds, images

    Template.log, Template.pending = [_HELD], 'error'
    states = iter([{'of another process': 'building'}, {}])
    monkeypatch.setattr(builds, 'live', lambda name: next(states))
    monkeypatch.setattr(builds.time, 'sleep', lambda seconds: None)
    with pytest.raises(IncompatibleTaskError):
        images.image_template('python:stable')
    assert asked == []
