"""Harbor selects independent phase images through the normal sandbox runner."""

import base64
import io
import re
import shutil
import tarfile
from pathlib import Path

import pytest

from deepgym.core import DeepGym
from deepgym.exceptions import DeepGymError, IncompatibleTaskError, SandboxError
from deepgym.harbor import HarborEnvironment
from deepgym.harbor.agent import AgentRun
from deepgym.harbor.environment import RUN_SOLUTION
from deepgym.models import Environment
from deepgym.sandboxes import ExecResult
from deepgym.sandboxes.protocol import SandboxResources
from tests.harbor_folder_support import UNPACKS
from tests.test_harbor import HELLO
from tests.test_harbor_isolation import _ENCODED, _PASS, _box, _FakeClient, _inner
from tests.test_harbor_task_config import task_folder
from tests.test_sandboxes import FakeSandbox

VERIFIER = 'registry.example/grader@sha256:' + 'a' * 64


def _task(tmp_path: Path, *, image: str | None = None) -> Path:
    folder = shutil.copytree(HELLO, tmp_path / 'split')
    toml = folder / 'task.toml'
    config = toml.read_text().replace('[verifier]', '[verifier]\nenvironment_mode = "separate"')
    if image:
        config += f'\n[verifier.environment]\ndocker_image = "{image}"\n'
    toml.write_text(config)
    (folder / 'tests/Dockerfile').write_text('FROM python:3.12-slim\nCOPY oracle /opt/oracle\n')
    (folder / 'tests/oracle').write_text('private fixture')
    return folder


def test_verifier_image_overrides_build_and_agent_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, local_dg: DeepGym
) -> None:
    task = HarborEnvironment.from_dir(_task(tmp_path, image=VERIFIER))
    env = task.model_copy(update={'snapshot': 'agent-snapshot'})
    boxes = _FakeClient()
    snapshots = []

    def open_box(phase: Environment) -> FakeSandbox:
        snapshots.append(phase.snapshot)
        return boxes.open_sandbox(phase)

    monkeypatch.setattr(local_dg, 'open_sandbox', open_box)
    result = local_dg.run(env, 'echo hello > hello.txt')

    assert boxes.images == ['python:3.12-slim', VERIFIER]
    assert snapshots == ['agent-snapshot', None]
    assert result.passed and result.sandbox_id == boxes.boxes[1].id
    assert all(box.deleted for box in boxes.boxes)


@pytest.mark.parametrize('declares_separate', [True, False])
def test_verifier_dockerfile_builds_from_its_own_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, declares_separate: bool
) -> None:
    folder = _task(tmp_path)
    if not declares_separate:
        toml = folder / 'task.toml'
        toml.write_text(toml.read_text().replace('environment_mode = "separate"\n', ''))
    built = []

    def build(backend: str, context: Path, *, resources: SandboxResources) -> str:
        built.append((backend, context))
        assert (context / 'oracle').read_text() == 'private fixture'
        return 'deepgym-build:grader'

    monkeypatch.setattr('deepgym.harbor.images.build_image', build)
    boxes = _FakeClient()
    result = HarborEnvironment.from_dir(folder).run_with_deepgym(boxes, 'true')  # type: ignore[arg-type]

    assert built == [('docker', (folder / 'tests').resolve())]
    assert boxes.images == ['python:3.12-slim', 'deepgym-build:grader']
    assert result.passed


def test_unsupported_verifier_build_stops_before_agent(tmp_path: Path) -> None:
    boxes = _FakeClient()
    boxes.backend = 'modal'
    boxes.strict = False
    # Use a resolved image so the test never needs a registry lookup.
    env = HarborEnvironment.from_dir(_task(tmp_path)).model_copy(update={'image': 'fixture'})

    with pytest.raises(DeepGymError, match="mode='e2b', or give the task a prebuilt image"):
        env.run_with_deepgym(boxes, 'true')  # type: ignore[arg-type]
    assert not boxes.boxes


@pytest.mark.parametrize(
    ('dockerfile', 'config'),
    [('', ''), ('USER app\n', ''), ('', '[agent]\nuser="root"\n')],
)
def test_modal_requires_registry_image_before_resolving_user(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dockerfile: str, config: str
) -> None:
    folder = task_folder(tmp_path, '[environment]\nworkdir="/app"\n' + config)
    context = folder / 'environment'
    context.mkdir()
    (context / 'Dockerfile').write_text('FROM base\n' + dockerfile)
    monkeypatch.delenv('DEEPGYM_HARBOR_STRICT', raising=False)
    monkeypatch.setattr('deepgym.core.check_provider', lambda provider: None)
    env = HarborEnvironment.from_dir(folder)
    with pytest.raises(IncompatibleTaskError, match='^modal sandboxes boot registry images only'):
        env.phases(DeepGym(mode='modal'))


def test_removed_verifier_build_does_not_change_the_grading_image(tmp_path: Path) -> None:
    folder = _task(tmp_path)
    env = HarborEnvironment.from_dir(folder)
    (folder / 'tests/Dockerfile').unlink()
    boxes = _FakeClient()
    with pytest.raises(DeepGymError, match='tests/Dockerfile is unavailable'):
        env.run_with_deepgym(boxes, 'true')  # type: ignore[arg-type]
    assert not boxes.boxes


def test_missing_verifier_image_does_not_grade_in_agent_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, local_dg: DeepGym
) -> None:
    boxes = _FakeClient()
    attempted = []

    def open_box(phase: Environment) -> FakeSandbox:
        attempted.append(phase.image)
        if phase.image == VERIFIER:
            raise SandboxError('verifier image unavailable')
        return boxes.open_sandbox(phase)

    monkeypatch.setattr(local_dg, 'open_sandbox', open_box)
    with pytest.raises(SandboxError, match='verifier image unavailable'):
        local_dg.run(HarborEnvironment.from_dir(_task(tmp_path, image=VERIFIER)), 'true')
    assert attempted == ['python:3.12-slim', VERIFIER]
    assert len(boxes.boxes) == 1 and boxes.boxes[0].deleted


def test_verifier_cwd_keeps_artifact_paths_and_baked_tests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, local_dg: DeepGym
) -> None:
    folder = _task(tmp_path, image=VERIFIER)
    config = folder / 'task.toml'
    config.write_text(
        config.read_text() + 'workdir = "/grader"\n[[artifacts]]\nsource = "answer"\n'
    )
    task = HarborEnvironment.from_dir(folder)
    agent = _box(_ENCODED, workdir='/app')
    grader = _box(_PASS, workdir='/grader')
    boxes = iter((agent, grader))
    monkeypatch.setattr(local_dg, 'open_sandbox', lambda env: next(boxes))
    test_dirs = []
    execute = grader.exec

    def record(command: str, **kwargs: object) -> ExecResult:
        if '/bin/bash -c /tests/test.sh' in command:
            test_dirs.append(kwargs['cwd'])
        return execute(command, **kwargs)

    monkeypatch.setattr(grader, 'exec', record)
    assert local_dg.run(task, 'echo hello > answer').passed
    assert test_dirs == ['/grader']
    staged = next(_inner(cmd) for cmd in grader.commands if 'tar -xzf' in cmd)
    assert '-C /tests' in staged and 'rm -rf /tests' not in staged
    restore = next(_inner(cmd) for cmd in grader.commands if UNPACKS in cmd)
    assert '/app/answer' in restore and '/grader/answer' not in restore


def test_reference_alone_unpacks_its_files_at_solution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, local_dg: DeepGym
) -> None:
    folder = _task(tmp_path)
    solve = b'cat /solution/reference.json > answer.json\n'
    (folder / 'solution/solve.sh').write_bytes(solve)
    (folder / 'solution/reference.json').write_bytes(b'{"answer": true}\n')
    env = HarborEnvironment.from_dir(folder)
    reference = env.reference_solution
    assert reference and reference.startswith('solution=/solution\n')
    (encoded,) = re.findall(r"echo '([A-Za-z0-9+/=]+)' \| base64 -d", reference)
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(encoded))) as archive:
        for filename, expected in [('solve.sh', solve), ('reference.json', b'{"answer": true}\n')]:
            member = archive.extractfile(filename)
            assert member is not None and member.read() == expected

    uploads: dict[str, dict[str, bytes]] = {}

    def record(box: FakeSandbox, content: bytes, path: str) -> None:
        uploads.setdefault(box.id, {})[path] = content

    monkeypatch.setattr(FakeSandbox, 'upload', record)
    boxes = _FakeClient()
    monkeypatch.setattr(local_dg, 'open_sandbox', boxes.open_sandbox)
    appended = reference + 'printf "done\\n"\n'
    looked_first = reference.removesuffix(RUN_SOLUTION) + 'ls\n' + RUN_SOLUTION
    lookalike = 'solution=/solution\ntrue\n'
    prepare = 'install -d -m 700 -o dgagent /solution'
    solutions = dict.fromkeys((reference, appended, looked_first), True)
    for script, needs_solution in (*solutions.items(), (lookalike, False)):
        assert isinstance(env.run_agent_phase(local_dg, script), AgentRun)
        box = boxes.boxes[-1]
        assert any(prepare in cmd for cmd in box.commands) == needs_solution
        assert uploads[box.id]['/opt/deepgym-harbor/agent.sh'] == script.encode()
        assert any(encoded.encode() in data for data in uploads[box.id].values()) == needs_solution
