"""Exercise Harbor's artifact boundary with real files and the fake sandbox transport."""

import io
import os
import shutil
import tarfile
from pathlib import Path

import pytest

from deepgym.exceptions import ActionError, SandboxError
from deepgym.harbor.agent import run_agent
from deepgym.harbor.artifacts import (
    CONFLICT_EXIT,
    ArtifactConflictError,
    _declared_file_target,
    install,
    pack,
    unpack,
)
from deepgym.harbor.task import HARNESS_PATHS, HarborArtifact, HarborTask
from deepgym.sandboxes import ExecResult
from deepgym.session import SandboxBackend
from tests.test_harbor import HELLO
from tests.test_harbor_isolation import _ENCODED, _box, _inner


def test_transfer_selects_files_and_preserves_verifier_image(tmp_path: Path) -> None:
    workspace = tmp_path.resolve() / 'workspace'
    package = workspace / 'package'
    cache = package / 'nested/__pycache__'
    cache.mkdir(parents=True)
    (cache / 'bytecode').write_bytes(b'skip')
    (package / 'nested/old.pyc').write_bytes(b'skip')
    script = package / 'tool'
    script.write_bytes(b'new data')
    script.chmod(0o755)
    output = workspace / 'answer.json'
    output.write_bytes(b'[]')
    missing = workspace / 'absent'
    (workspace / 'unlisted').write_bytes(b'private agent data')
    sources = [(str(package), ['__pycache__', '*.pyc']), (str(output), []), (str(missing), [])]
    blob = io.BytesIO()
    pack(sources, blob)

    with tarfile.open(fileobj=io.BytesIO(blob.getvalue())) as archived:
        paths = {Path('/') / name for name in archived.getnames()}
        assert paths == {package, package / 'nested', script, output}
    # The verifier gets its independently built workspace, including private tests inside
    # the declared directory. Reuse the same absolute paths a separate sandbox would see.
    shutil.rmtree(workspace)
    package.mkdir(parents=True)
    (package / 'hidden-test').write_bytes(b'verifier test')
    (workspace / 'unlisted').write_bytes(b'verifier-only data')
    missing.write_bytes(b'stale prebuilt answer')
    stage = tmp_path / 'stage'
    stage.mkdir()
    unpack(sources, io.BytesIO(blob.getvalue()), stage)
    install(sources, stage)
    assert output.read_bytes() == b'[]' and script.read_bytes() == b'new data'
    assert (script.stat().st_mode & 0o777) == 0o755
    assert (package / 'hidden-test').read_bytes() == b'verifier test'
    assert (workspace / 'unlisted').read_bytes() == b'verifier-only data'
    assert not cache.exists() and not missing.exists()


@pytest.mark.parametrize('explicit', [True, False], ids=['declared', 'whole-workdir-overlay'])
def test_directory_artifacts_omit_links_preserving_regular_files(
    tmp_path: Path, explicit: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    work = tmp_path.resolve() / 'work'
    work.mkdir()
    output = work / 'answer.txt'
    output.write_bytes(b'answer')
    other = tmp_path.resolve() / 'other'
    other.write_bytes(b'outside')
    (work / 'alias').symlink_to(output.name)
    (work / 'cycle').symlink_to('cycle')
    (work / 'build').mkdir()
    (work / 'build/libexample.so').symlink_to('/usr/lib/libexample.so')
    (work / 'venv/bin').mkdir(parents=True)
    (work / 'venv/bin/python').symlink_to('/usr/bin/python3')
    for dependency, filename in [('.venv/bin', 'python'), ('node_modules', 'package')]:
        directory = work / dependency
        directory.mkdir(parents=True)
        (directory / filename).symlink_to(other)
        (directory / 'regular').write_bytes(b'package data')
    (work / 'directory-alias').symlink_to('node_modules', target_is_directory=True)
    task = HarborTask.from_dir(HELLO).model_copy(
        update={
            'artifacts': (HarborArtifact(source=str(work)),) if explicit else None,
            'verifier_docker_image': 'grader',
        }
    )
    sources = task.resolved_artifacts(str(work))
    assert sources is not None
    blob = io.BytesIO()
    pack(sources, blob)
    blob.seek(0)
    with tarfile.open(fileobj=blob) as archive:
        assert all(item.isdir() or item.isreg() for item in archive)
        files = {
            (Path('/') / item.name).relative_to(work).as_posix(): archive.extractfile(item).read()
            for item in archive
            if item.isreg()
        }
    assert files == {
        'answer.txt': b'answer',
        '.venv/bin/regular': b'package data',
        'node_modules/regular': b'package data',
    }

    said = (
        f'Left by the agent: {str(work)!r}: 3 files, 30 bytes; 7 links not handed over, the first '
    )
    said += f'{str(work / ".venv/bin/python")!r}\n'
    assert capsys.readouterr().err == said


def test_external_artifact_directory_omits_version_link(tmp_path: Path) -> None:
    work = tmp_path.resolve() / 'work'
    work.mkdir()
    output = work.parent / 'out'
    version = output / 'v1'
    version.mkdir(parents=True)
    (version / 'result.json').write_bytes(b'{}')
    (output / 'current').symlink_to('v1', target_is_directory=True)
    task = HarborTask.from_dir(HELLO).model_copy(
        update={'workdir': str(work), 'artifacts': (HarborArtifact(source=str(output)),)}
    )
    blob = io.BytesIO()
    sources = task.resolved_artifacts(str(work))
    assert sources is not None
    pack(sources, blob)
    blob.seek(0)
    with tarfile.open(fileobj=blob) as archive:
        assert {Path('/') / name for name in archive.getnames()} == {
            output,
            version,
            version / 'result.json',
        }


def test_declared_answer_link_copies_only_its_contained_target(tmp_path: Path) -> None:
    output = tmp_path.resolve() / 'out'
    versions = output / 'v1'
    versions.mkdir(parents=True)
    target = versions / 'result.json'
    target.write_bytes(b'["v2"]')
    answer = output / 'answer.json'
    answer.symlink_to(target.relative_to(output))
    sources = [(str(answer), [])]
    blob = io.BytesIO()
    pack(sources, blob)
    blob.seek(0)
    with tarfile.open(fileobj=blob) as archive:
        (member,) = archive.getmembers()
        assert member.name == answer.relative_to('/').as_posix()
        assert member.isreg()
        assert archive.extractfile(member).read() == target.read_bytes()
    stage = tmp_path / 'stage'
    stage.mkdir()
    blob.seek(0)
    unpack(sources, blob, stage)
    install(sources, stage)
    assert not answer.is_symlink()
    assert answer.read_bytes() == b'["v2"]'


def test_uncollectable_declared_links_have_diagnostics(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    work = tmp_path.resolve() / 'work'
    work.mkdir()
    outside = tmp_path.resolve() / 'external'
    outside.write_bytes(b'external submission')
    (work / 'outside').symlink_to(outside)
    (work / 'broken').symlink_to('missing')
    (work / 'cycle').symlink_to('cycle')
    sibling = work / 'sibling'
    sibling.mkdir()
    (sibling / 'answer').write_bytes(b'excluded')
    (work / 'dir').symlink_to(sibling, target_is_directory=True)
    (work / 'filtered').symlink_to(sibling / 'answer')

    names = ['outside', 'broken', 'cycle', 'dir', 'dir/answer', 'filtered']
    sources = [(str(work / name), ['sibling'] if name == 'filtered' else []) for name in names]
    sources.append((str(outside), []))
    blob = io.BytesIO()
    pack(sources, blob)
    *notices, handed_over = capsys.readouterr().err.splitlines()
    assert handed_over == f'Left by the agent: {str(outside)!r}: 1 file, 19 bytes'
    assert len(notices) == len(names)
    for name, notice in zip(names, notices, strict=True):
        assert notice.startswith(f'Left by the agent: {str(work / name)!r}: not handed over, ')
    assert 'outside the output directory' in notices[0]
    assert 'not a regular file' in notices[3]
    assert 'linked parent' in notices[4]
    assert 'excluded' in notices[5]
    blob.seek(0)
    with tarfile.open(fileobj=blob) as archive:
        assert archive.getnames() == [outside.relative_to('/').as_posix()]


def test_root_cannot_authorize_an_arbitrary_link_target(capsys: pytest.CaptureFixture[str]) -> None:
    assert _declared_file_target(Path('/answer.json'), []) is None
    assert 'no containing output directory' in capsys.readouterr().err


def test_install_never_writes_through_verifier_parent_link(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    safe = root / 'baseline'
    safe.mkdir()
    original = safe / 'answer'
    original.write_bytes(b'baseline')
    alias = root / 'alias'
    alias.symlink_to(safe, target_is_directory=True)
    output = alias / 'answer'
    sources = [(str(output), [])]
    stage = root / 'stage'
    stage.mkdir()
    install(sources, stage)
    submitted = stage / output.relative_to('/')
    submitted.parent.mkdir(parents=True)
    submitted.write_bytes(b'submission')
    with pytest.raises(ValueError, match='verifier artifact parent is linked'):
        install(sources, stage)
    assert original.read_bytes() == b'baseline'


def test_restore_refuses_undeclared_and_linked_members(tmp_path: Path) -> None:
    output = tmp_path.resolve() / 'out'
    sources = [(str(output), ['cache'])]
    stage = tmp_path / 'stage'
    stage.mkdir()
    for path, kind, message in [
        (str(output).lstrip('/') + 'side', tarfile.REGTYPE, 'undeclared'),
        (str(output).lstrip('/'), tarfile.SYMTYPE, 'member type'),
        (str(output / 'cache' / 'entry').lstrip('/'), tarfile.REGTYPE, 'undeclared'),
    ]:
        blob = io.BytesIO()
        with tarfile.open(fileobj=blob, mode='w:gz') as archive:
            member = tarfile.TarInfo(path)
            member.type = kind
            archive.addfile(member)
        with pytest.raises(ValueError, match=message):
            unpack(sources, io.BytesIO(blob.getvalue()), stage)
    assert not list(stage.iterdir())


def test_install_replaces_an_inode_without_modifying_its_other_names(tmp_path: Path) -> None:
    target = tmp_path.resolve() / 'output'
    target.write_bytes(b'original')
    other = tmp_path / 'sibling'
    os.link(target, other)
    stage = tmp_path / 'stage'
    incoming = stage / target.relative_to('/')
    incoming.parent.mkdir(parents=True)
    incoming.write_bytes(b'updated')
    install([(str(target), [])], stage)
    assert (target.read_bytes(), other.read_bytes()) == (b'updated', b'original')
    target.unlink()
    target.mkdir()
    (target / 'hidden').touch()
    with pytest.raises(ArtifactConflictError):
        install([(str(target), [])], stage)
    assert (target / 'hidden').is_file()
    incoming.unlink()
    with pytest.raises(ArtifactConflictError, match='missing artifact'):
        install([(str(target), [])], stage)
    assert (target / 'hidden').is_file()


def test_shared_tmp_is_never_handed_over_or_replaced() -> None:
    artifact = HarborArtifact(source='/tmp/answer.json')
    task = HarborTask.from_dir(HELLO).model_copy(
        update={'workdir': '/tmp', 'artifacts': (artifact,)}
    )
    box = _box(_ENCODED, workdir='/tmp')
    run = run_agent(box, task, 'echo "[]" > /tmp/answer.json')
    assert run.workdir == '/tmp'
    assert not any('chown -R dgagent:' in command for command in box.commands)
    pack_command = next(_inner(c) for c in box.commands if 'kill -9 -1' in c)
    assert pack_command.count('/usr/bin/setpriv --reuid=997') == 2
    assert 'tar -C /tmp' not in pack_command and '"/tmp/answer.json"' in pack_command

    grader = _box(workdir='/tmp')  # its image has such a file itself
    backend = SandboxBackend(
        grader, '/tmp', allow_tmp=True, own_workdir=False, reserved=HARNESS_PATHS
    )
    with pytest.raises(SandboxError, match='requires declared artifacts'):
        backend.restore_workdir(b'unsafe')
    backend.restore_workdir(
        run.workspace, artifacts=[(artifact.source, [])], artifact_workdir='/tmp'
    )
    overlay = _inner(grader.commands[-1])
    assert overlay.count('/usr/bin/setpriv --reuid=997') == 2
    assert 'rm -rf /tmp' not in overlay and 'chown -R' not in overlay


def test_artifact_shape_conflict_is_an_action_error() -> None:
    box = _box()
    backend = SandboxBackend(box, '/app', own_workdir=False, reserved=HARNESS_PATHS)
    original = box.exec

    def conflict(command: str, **kwargs: object) -> ExecResult:
        result = original(command, **kwargs)
        if 'unpack' in command:
            return result._replace(exit_code=CONFLICT_EXIT, output='populated verifier directory')
        return result

    box.exec = conflict
    with pytest.raises(ActionError, match='populated verifier directory'):
        backend.restore_workdir(
            b'archive', artifacts=[('/app/result', [])], artifact_workdir='/app'
        )


def test_repeated_sources_collect_the_union_and_emit_each_member_once(tmp_path: Path) -> None:
    root = tmp_path.resolve() / 'out'
    root.mkdir()
    for name in ('first', 'second', 'common', 'skip'):
        (root / name).touch()
    first = HarborArtifact(source='out', exclude=('first', 'skip'))
    second = HarborArtifact(source=str(root), exclude=('second', 'skip'))
    task = HarborTask.from_dir(HELLO).model_copy(update={'artifacts': (first, second)})
    sources = task.resolved_artifacts(str(tmp_path.resolve()))
    assert sources == ((str(root), first.exclude), (str(root), second.exclude))
    blob = io.BytesIO()
    pack(sources, blob)
    with tarfile.open(fileobj=io.BytesIO(blob.getvalue())) as archive:
        assert sorted(Path(n).name for n in archive.getnames()) == [
            'common',
            'first',
            'out',
            'second',
        ]
    stage = tmp_path / 'staging'
    stage.mkdir()
    unpack(sources, io.BytesIO(blob.getvalue()), stage)
    assert not (stage / (root / 'skip').relative_to('/')).exists()


def test_dedicated_grader_without_manifest_overlays_original_workdir(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    work, grader = root / 'work', root / 'grader'
    work.mkdir()
    (work / 'submission').write_text('submitted')
    task = HarborTask.from_dir(HELLO).model_copy(
        update={
            'workdir': str(work),
            'verifier_workdir': str(grader),
            'verifier_docker_image': 'grader',
        }
    )
    assert task.artifacts is None
    sources = task.resolved_artifacts(str(work))
    assert sources == ((str(work), ()),)
    blob = io.BytesIO()
    pack(sources, blob)

    work.rename(root / 'agent-workspace')
    work.mkdir()
    grader.mkdir()
    (work / 'baked-test').write_text('private test')
    (grader / 'oracle').write_text('private oracle')
    stage = root / 'stage'
    stage.mkdir()
    unpack(sources, io.BytesIO(blob.getvalue()), stage)
    install(sources, stage)
    assert (work / 'submission').read_text() == 'submitted'
    assert (work / 'baked-test').read_text() == 'private test'
    assert (grader / 'oracle').read_text() == 'private oracle'
    assert not (grader / 'submission').exists()
