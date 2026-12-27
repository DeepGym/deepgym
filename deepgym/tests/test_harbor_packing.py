"""An image without tar or gzip can't hand over a work directory or the tests. No answer gets a 0
for that: setup asks before an agent acts, and before a grader gets what one left."""

import shutil
import subprocess
from pathlib import Path

import pytest

from deepgym.core import DeepGym
from deepgym.exceptions import SandboxError
from deepgym.harbor import HarborEnvironment, HarborTask
from deepgym.harbor.task import HarborArtifact
from deepgym.sandboxes import ExecResult
from deepgym.session import _CAN_PACK, _STAGING_DIR
from tests.harbor_folder_support import agent, failing, graded, grader
from tests.test_harbor import HELLO
from tests.test_sandboxes import FakeSandbox

ASKS = '-czf /dev/null'
SAID = 'the image cannot pack files, as a Harbor task needs it to. Install tar and gzip in it: '
LACKS = ExecResult(1, f'{SAID}sh: tar: not found\n')
DECLARED = {'artifacts': (HarborArtifact(source='answer'),)}
OWN_GRADER = {'verifier_docker_image': 'python:3.12-slim'}


def _asked(box: FakeSandbox) -> bool:
    return any(ASKS in command for command in box.commands)


def _gzips_by_itself() -> bool:
    """Whether this machine's tar needs no gzip, as that of macOS and of BusyBox."""
    said = subprocess.run(['tar', '--version'], capture_output=True, text=True).stdout
    return 'GNU tar' not in said


@pytest.mark.parametrize('lacks', ['nothing', 'tar', 'gzip'])
def test_setup_packs_an_empty_folder(tmp_path: Path, lacks: str) -> None:
    if lacks == 'gzip' and _gzips_by_itself():
        pytest.skip('this tar needs no gzip')
    tools, staging = tmp_path / 'bin', tmp_path / 'staging'
    tools.mkdir()
    staging.mkdir()
    for name in {'tar', 'gzip'} - {lacks}:
        (tools / name).symlink_to(shutil.which(name) or name)
    command = f'set -eu\n{_CAN_PACK.replace(_STAGING_DIR, str(staging))}echo goes on'

    done = subprocess.run(
        ['/bin/sh', '-c', command], env={'PATH': str(tools)}, capture_output=True, text=True
    )

    if lacks == 'nothing':
        assert (done.returncode, done.stdout) == (0, 'goes on\n')
    else:
        assert done.returncode == 1 and done.stdout.startswith(SAID)
        assert f'{lacks}: ' in done.stdout.removeprefix(SAID)


def test_an_agent_does_not_begin_there(local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch) -> None:
    box = failing(agent(), ASKS, LACKS)
    monkeypatch.setattr(local_dg, 'open_sandbox', lambda env: box)

    (result,) = local_dg.run_batch(HarborEnvironment.from_dir(HELLO), ['true']).results

    assert not result.has_verdict
    assert result.output.startswith(f'Could not prepare the sandbox: {SAID}')
    assert box.deleted and box.uploads == []


def test_a_grader_takes_nothing_over_there(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    box = failing(grader(), ASKS, LACKS)

    with pytest.raises(SandboxError, match=SAID):
        graded(local_dg, monkeypatch, agent(), None, box)

    assert box.deleted and box.uploads == []


@pytest.mark.parametrize(
    ('update', 'asked'),
    [
        ({}, True),
        (DECLARED, True),
        ({'verifier_workdir': '/elsewhere'}, True),
        (OWN_GRADER, False),
        (OWN_GRADER | DECLARED, False),
    ],
    ids=['as it is', 'declared outputs', 'another folder', 'its own grader', 'both'],
)
def test_the_agents_image_is_asked_if_the_grader_uses_it_too(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch, update: dict[str, object], asked: bool
) -> None:
    """Python packs the work for a grader with an image of its own, so an agent's image without
    tar is graded there."""
    left = agent() if asked else failing(agent(), 'tar -C ', LACKS)

    result, checked = graded(local_dg, monkeypatch, left, update)

    assert result.passed
    assert (_asked(left), _asked(checked)) == (asked, True)


def test_the_references_script_unpacks_its_files_with_tar(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = HarborEnvironment.from_task(HarborTask.from_dir(HELLO).model_copy(update=OWN_GRADER))
    boxes = iter((left := agent(), grader()))
    monkeypatch.setattr(local_dg, 'open_sandbox', lambda env: next(boxes))

    assert local_dg.run(env, env.reference_solution).passed and _asked(left)


def test_a_dockerfile_beside_the_tests_is_a_grader_image_too(tmp_path: Path) -> None:
    folder = shutil.copytree(HELLO, tmp_path / 'hello')
    assert not HarborTask.from_dir(folder).has_own_grader
    (folder / 'tests/Dockerfile').write_text('FROM python:3.12-slim\n')
    assert HarborTask.from_dir(folder).has_own_grader
