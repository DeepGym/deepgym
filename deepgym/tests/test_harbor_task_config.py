"""Harbor's artifact declarations and per-verifier image configuration."""

from pathlib import Path

import pytest

from deepgym.harbor import HarborEnvironment, HarborTask
from deepgym.traces.schema import environment_sha256


def task_folder(root: Path, config: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / 'tests').mkdir(exist_ok=True)
    (root / 'instruction.md').write_text('Write the requested output.\n')
    (root / 'tests/test.sh').write_text('exit 0\n')
    (root / 'task.toml').write_text(config)
    return root


def test_artifact_forms_preserve_scope_and_exclusions(tmp_path: Path) -> None:
    config = (
        'artifacts = ["/tmp/answer.json", {source="output", destination="outputs", '
        'exclude=["__pycache__", "*.pyc"], service="main"}]\n'
        '[environment]\nworkdir="/tmp"\ndocker_image="agent"\n'
    )
    task = HarborTask.from_dir(task_folder(tmp_path, config))
    assert task.workdir == '/tmp'
    assert task.artifacts is not None
    answer, outputs = task.artifacts
    assert answer.resolved_source('/tmp') == '/tmp/answer.json'
    assert outputs.resolved_source('/tmp') == '/tmp/output'
    assert outputs.destination == 'outputs'
    assert outputs.exclude == ('__pycache__', '*.pyc')
    assert HarborTask.model_validate_json(task.model_dump_json()) == task


def test_omitted_and_empty_artifacts_have_distinct_fingerprints(tmp_path: Path) -> None:
    folder = task_folder(tmp_path, '[environment]\nworkdir="/app"\ndocker_image="agent"')
    before = HarborEnvironment.from_dir(folder)
    assert before.harbor_task.artifacts is None
    config = folder / 'task.toml'
    config.write_text('artifacts = []\n' + config.read_text())
    after = HarborEnvironment.from_dir(folder)
    assert after.harbor_task.artifacts == ()
    assert environment_sha256(after) != environment_sha256(before)
    config.write_text('artifacts=[]\n[environment]\nworkdir="/tmp"')
    task = HarborTask.from_dir(folder)
    assert task.workdir == '/tmp' and task.resolved_artifacts('/tmp') == ()


@pytest.mark.parametrize(
    'config',
    [
        '[environment]\nworkdir="/tmp"',
        'artifacts=["/tmp"]\n[environment]\nworkdir="/tmp"',
        '[[artifacts]]\nsource="."\n[environment]\nworkdir="/tmp"',
        'artifacts=["/"]',
        'artifacts=["/home/dgagent/.profile"]',
        'artifacts=["/tests/test.sh"]',
        'artifacts=["../answer.json"]',
        'artifacts=[{source="output", destination="../outside"}]',
        'artifacts=[{source="output", destination="out\\u0000"}]',
        'artifacts=[{source="output", service="sidecar"}]',
    ],
)
def test_rejects_unsafe_transfer_locations(tmp_path: Path, config: str) -> None:
    with pytest.raises(ValueError, match='Invalid Harbor task'):
        HarborTask.from_dir(task_folder(tmp_path, config))


def test_verifier_build_context_and_image_fingerprint(tmp_path: Path) -> None:
    config = (
        '[environment]\ndocker_image="agent"\n'
        '[verifier]\nenvironment_mode="separate"\n'
        '[verifier.environment]\nworkdir="/grader"\nnetwork_mode="no-network"\n'
    )
    folder = task_folder(tmp_path, config)
    dockerfile = folder / 'tests/Dockerfile'
    dockerfile.write_text('FROM scratch\n')
    env = HarborEnvironment.from_dir(folder)
    task = env.harbor_task
    assert task.verifier_docker_image is None
    assert task.verifier_dockerfile == dockerfile
    assert task.verifier_workdir == '/grader'
    assert task.verifier_build_context == (folder / 'tests').resolve()
    assert task.verifier_network == 'no-network'
    before = environment_sha256(env)
    dockerfile.chmod(0o755)
    assert environment_sha256(HarborEnvironment.from_dir(folder)) != before

    (folder / 'task.toml').write_text(config + 'docker_image="grader"\n')
    env = HarborEnvironment.from_dir(folder)
    assert env.harbor_task.verifier_docker_image == 'grader'
    pulled = environment_sha256(env)
    dockerfile.chmod(0o644)
    assert environment_sha256(HarborEnvironment.from_dir(folder)) == pulled


def test_verifier_context_refuses_links_to_sibling_folder(tmp_path: Path) -> None:
    folder = task_folder(tmp_path, '[environment]\ndocker_image="agent"\n')
    (folder / 'tests/Dockerfile').write_text('FROM scratch\n')
    (folder / 'tests/linked').symlink_to('../instruction.md')
    with pytest.raises(ValueError, match='links outside tests/'):
        HarborTask.from_dir(folder)


def test_shared_mode_and_separate_verifier_definition_conflict(tmp_path: Path) -> None:
    config = '[verifier]\nenvironment_mode="shared"\n[verifier.environment]\ndocker_image="grader"'
    with pytest.raises(ValueError, match='shared conflicts'):
        HarborTask.from_dir(task_folder(tmp_path, config))


def test_blank_verifier_image_cannot_select_a_provider_default(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match='verifier docker_image cannot be blank'):
        HarborTask.from_dir(task_folder(tmp_path, '[verifier.environment]\ndocker_image="  "'))


def test_fingerprint_fails_if_declared_verifier_build_input_disappears(tmp_path: Path) -> None:
    folder = task_folder(tmp_path, '[environment]\ndocker_image="agent"')
    dockerfile = folder / 'tests/Dockerfile'
    dockerfile.write_text('FROM scratch\n')
    env = HarborEnvironment.from_dir(folder)
    dockerfile.unlink()
    with pytest.raises(ValueError, match='verifier tests/Dockerfile is unavailable'):
        environment_sha256(env)


@pytest.mark.parametrize(
    ('memory', 'mb'), [('2G', 2048), ('1.5g', 1536), ('512M', 512), ('1024K', 1), ('1025K', 2)]
)
def test_legacy_memory_and_fractional_cores(tmp_path: Path, memory: str, mb: int) -> None:
    config = f'[environment]\ncpus=1.5\nmemory="{memory}"'
    task = HarborTask.from_dir(task_folder(tmp_path, config))
    assert task.resources.cpus == 2 and task.resources.memory_mb == mb
    assert task.verifier_resources == task.resources
    assert HarborTask.model_validate_json(task.model_dump_json()) == task


@pytest.mark.parametrize('config', ['cpus=0', 'memory_mb=-1', 'memory="2G"\nmemory_mb=512'])
def test_refuse_invalid_resource_requests(tmp_path: Path, config: str) -> None:
    with pytest.raises(ValueError, match='Invalid Harbor task'):
        HarborTask.from_dir(task_folder(tmp_path, '[environment]\n' + config))


@pytest.mark.parametrize(
    ('at', 'given', 'name'),
    [
        ('shop', '.', 'shop'),
        ('shop/tests', '..', 'shop'),
        ('.', 'shop', 'shop'),
        ('.', 'mine', 'mine'),
    ],
    ids=['from within', 'from below', 'from above', 'by a link'],
)
def test_a_task_has_the_name_of_the_folder_that_was_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, at: str, given: str, name: str
) -> None:
    task_folder(tmp_path / 'shop', '[environment]\ndocker_image="agent"\n')
    (tmp_path / 'mine').symlink_to('shop')
    monkeypatch.chdir(tmp_path / at)
    assert HarborTask.from_dir(Path(given)).name == name
