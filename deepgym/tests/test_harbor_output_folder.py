"""Harbor's folder for what an agent hands in, /logs/artifacts. An agent can write to it, a task may
declare it, and a grader on a clean machine gets what is in it, declared or not. The rest of /logs
stays refused."""

from __future__ import annotations

import io
import os
import subprocess
import tarfile
from pathlib import Path

import pytest

from deepgym.core import DeepGym
from deepgym.exceptions import DeepGymError, SandboxError
from deepgym.harbor import HarborTask
from deepgym.harbor.agent import ISOLATED, agent_backend, run_agent
from deepgym.harbor.artifacts import pack
from deepgym.harbor.handed_in import SAID
from deepgym.harbor.task import HARNESS_PATHS, HarborArtifact
from deepgym.sandboxes import ExecResult
from deepgym.session import SandboxBackend, _artifact_command, check_workdir
from tests.harbor_folder_support import (
    FOLDER,
    HOLDS_TWO,
    PACKS,
    agent,
    failing,
    graded,
    restores,
)
from tests.test_harbor import HELLO
from tests.test_harbor_isolation import (
    _ENCODED,
    _PASS,
    _RUN_TESTS,
    _WORKSPACE,
    _box,
    _index,
    _inner,
)

NOT_AS_ROOT = pytest.mark.skipif(os.geteuid() == 0, reason='root reads any file')
EMPTY = (f'ls -A {FOLDER}', '0\n')
OTHER = {'artifacts': (HarborArtifact(source='answer'),)}
SEPARATE = {'verifier_environment_mode': 'separate'}
IMAGE = {**SEPARATE, 'verifier_docker_image': 'grader'}
ITSELF = {'artifacts': (HarborArtifact(source=FOLDER, exclude=('*.log',)),)}
A_FILE = {'artifacts': (HarborArtifact(source=f'{FOLDER}/model.patch'),)}


@pytest.mark.parametrize(
    ('source', 'path'),
    [
        (FOLDER, FOLDER),
        (f'{FOLDER}/', FOLDER),
        (f'{FOLDER}/model.patch', f'{FOLDER}/model.patch'),
        ('//logs/.//artifacts/a/b', f'{FOLDER}/a/b'),
    ],
)
def test_a_task_may_declare_the_folder_and_what_is_in_it(source: str, path: str) -> None:
    assert HarborArtifact(source=source).resolved_source('/app') == path


@pytest.mark.parametrize(
    'source',
    [
        *('/logs', '/logs/', '/logs/verifier', '/logs/verifier/reward.txt', '/logs/agent'),
        *(f'{FOLDER}2', f'{FOLDER}/..', f'{FOLDER}/../verifier', f'{FOLDER}/a/../../verifier'),
        *('/', '/tests', '/tests/test.sh', '/solution', '/opt/deepgym-harbor', '/home/dgagent'),
    ],
)
def test_every_neighbour_stays_refused(source: str) -> None:
    with pytest.raises(ValueError):
        HarborArtifact(source=source)
    reserved = (*HARNESS_PATHS, '/home/dgagent')
    with pytest.raises(ValueError):  # Also where the path comes from somewhere else.
        check_workdir(source, reserved, output=True)
    backend = SandboxBackend(_box(_ENCODED), '/app', reserved=reserved)
    with pytest.raises(ValueError):
        backend.archive_workdir(artifacts=((source, ()),))
    with pytest.raises((ValueError, SandboxError)):
        backend.restore_workdir(b'', artifacts=((source, ()),))


def test_a_work_directory_still_may_not_lie_in_the_folder() -> None:
    with pytest.raises(ValueError, match='overlaps /logs'):
        check_workdir(f'{FOLDER}/work', HARNESS_PATHS)
    with pytest.raises(ValueError, match='overlaps /logs'):
        HarborArtifact(source='verifier').resolved_source('/logs')


@pytest.mark.parametrize(
    'update',
    [{}, OTHER, SEPARATE, IMAGE, A_FILE],
    ids=['workdir', 'other', 'own', 'image', 'file'],
)
def test_a_clean_grader_gets_the_folder_before_its_reward_folder_is_emptied(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch, update: dict[str, object]
) -> None:
    result, grader = graded(local_dg, monkeypatch, agent(), update)

    assert result.passed
    (restored,) = restores(grader)
    assert restored < _index(grader, 'rm -rf /logs/verifier') < _index(grader, _RUN_TESTS)
    # The solver unpacks it on the side, and only root puts it in place.
    assert grader.commands[restored].count('/usr/bin/setpriv --reuid=997') == 1
    emptied = grader.commands[_index(grader, 'rm -rf /logs/verifier')]
    # Some tests write to it. If the image has a file there, they run all the same.
    assert f'{{ mkdir -p {FOLDER} 2>/dev/null || true; }}' in emptied


@pytest.mark.parametrize(('holds', 'update'), [(EMPTY, {}), (EMPTY, OTHER), (HOLDS_TWO, ITSELF)])
def test_nothing_is_handed_over_twice_or_for_nothing(
    local_dg: DeepGym,
    monkeypatch: pytest.MonkeyPatch,
    holds: tuple[str, str],
    update: dict[str, object],
) -> None:
    left = _box(holds, _ENCODED)
    result, grader = graded(local_dg, monkeypatch, left, update)

    assert result.passed and not restores(grader)
    assert sum(PACKS in command for command in left.commands) == (1 if update else 0)
    assert result.stderr == 'test log'


def test_no_program_in_the_folder_is_on_the_path_of_the_tests(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = ('/usr/bin/env -0', f'PATH={FOLDER}/bin:/usr/bin\0')
    within = (SAID, f'\n{SAID}[["{FOLDER}/bin"], []]\n')
    result, box = graded(local_dg, monkeypatch, agent(), None, _box(path, within, _PASS))
    assert ' PATH=/usr/bin ' in box.commands[_index(box, _RUN_TESTS)]
    assert result.stderr.count('part of PATH') == 1


def test_a_declared_folder_that_cannot_go_over_is_the_agents_zero(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    left = failing(agent(), FOLDER + '", ["*.log"]', ExecResult(1, 'the archive is too large'))
    result, _ = graded(local_dg, monkeypatch, left, ITSELF)
    assert result.score == 0 and result.has_verdict
    assert f'Failed to archive {FOLDER}: the archive is too large' in result.output


def test_the_run_says_what_there_was_of_each_output(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    declared = "Left by the agent: '/app/answer': not there"
    undeclared = f"Left by the agent: '{FOLDER}': 2 files, 9 bytes"
    said = (('["/app/answer", []]', declared), (f'["{FOLDER}", []]', undeclared))
    result, _ = graded(local_dg, monkeypatch, agent(*said), OTHER)
    assert result.stderr == f'{declared}\n{undeclared}\ntest log'


def test_the_packer_names_a_missing_and_an_empty_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    gone, empty = (tmp_path.resolve() / name for name in ('gone', 'empty'))
    empty.mkdir()
    pack([(str(path), ()) for path in (gone, empty)], io.BytesIO())
    assert capsys.readouterr().err.splitlines() == [
        f'Left by the agent: {str(gone)!r}: not there',
        f'Left by the agent: {str(empty)!r}: 0 files, 0 bytes',
    ]


def test_what_the_task_excludes_is_named_too(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The agent left it, so "0 files" alone would be no answer to "why 0?"."""
    folder = tmp_path.resolve() / 'out'
    folder.mkdir()
    (folder / 'answer.log').write_text('42')

    pack([(str(folder), ('*.log',))], io.BytesIO())

    assert capsys.readouterr().err == (
        f'Left by the agent: {str(folder)!r}: 0 files, 0 bytes; 1 excluded path not handed over, '
        f'{str(folder / "answer.log")!r}\n'
    )


def test_a_declared_output_that_is_no_file_is_an_error(tmp_path: Path) -> None:
    os.mkfifo(tmp_path / 'answer')
    with pytest.raises(ValueError, match='not a regular file or directory: .*/answer'):
        pack([(str(tmp_path.resolve() / 'answer'), ())], io.BytesIO())


@NOT_AS_ROOT
def test_what_cannot_go_over_stays_behind_alone_and_is_named(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = tmp_path.resolve() / 'out'
    (folder / 'closed').mkdir(parents=True)
    (folder / 'answer.txt').write_text('42\n')
    (folder / 'closed/log').write_text('x')
    (folder / 'roots.txt').write_text('x')
    (folder / 'reward').symlink_to('../verifier/reward.txt')
    os.mkfifo(folder / 'server.sock')
    (folder / 'roots.txt').chmod(0)
    (folder / 'closed').chmod(0)
    blob = io.BytesIO()
    try:
        pack([(str(folder), ())], blob)
    finally:
        (folder / 'closed').chmod(0o700)
    with tarfile.open(fileobj=io.BytesIO(blob.getvalue())) as archive:
        assert [Path(item.name).name for item in archive if item.isreg()] == ['answer.txt']
    said = capsys.readouterr().err
    assert said == (
        f'Left by the agent: {str(folder)!r}: 1 file, 3 bytes; '
        f'2 unreadable paths not handed over, the first {str(folder / "closed")!r}; '
        f'1 link not handed over, {str(folder / "reward")!r}; '
        f'1 special file not handed over, {str(folder / "server.sock")!r}\n'
    )


@NOT_AS_ROOT
def test_a_declared_file_that_cannot_be_read_is_an_error_in_one_line(tmp_path: Path) -> None:
    secret = tmp_path.resolve() / 'secret'
    secret.write_text('x')
    secret.chmod(0)
    command = _artifact_command('pack', ((str(secret), ()),))
    ran = subprocess.run(['sh', '-c', command], capture_output=True)
    assert ran.returncode == 1
    assert ran.stderr.decode() == f'[Errno 13] Permission denied: {str(secret)!r}\n'


def test_the_agents_user_owns_the_folder_before_the_script_runs() -> None:
    box = _box(_ENCODED)
    run = run_agent(box, HarborTask.from_dir(HELLO), 'true')
    made = _index(box, f'mkdir -p {FOLDER} && chown 997 {FOLDER} && chmod 755 {FOLDER}')
    assert made < _index(box, 'bash /opt/deepgym-harbor/agent.sh')
    assert run.workspace == _WORKSPACE and run.outputs == b''


def test_a_sandbox_without_the_folder_is_closed_and_never_the_agents_fault() -> None:
    box = failing(_box(_ENCODED), f'chown 997 {FOLDER}', ExecResult(1, 'Read-only file system'))
    with pytest.raises(SandboxError, match='Could not make /logs/artifacts: Read-only file system'):
        run_agent(box, HarborTask.from_dir(HELLO), 'true')
    assert box.deleted


def test_a_link_of_the_image_is_followed_to_where_the_folder_is() -> None:
    box = _box(('&& realpath /logs/artifacts', '/data/out\n'))
    backend = agent_backend(box, HarborTask.from_dir(HELLO), ISOLATED, isolate_processes=False)
    assert backend.output_dir == '/data/out'

    box = _box(('&& realpath /logs/artifacts', '/usr/share\n'))
    with pytest.raises(DeepGymError, match=r"/logs/artifacts leads to '/usr/share' in the image"):
        agent_backend(box, HarborTask.from_dir(HELLO), ISOLATED, isolate_processes=False)
    assert box.deleted


def test_what_the_task_declares_in_the_folder_goes_over_by_its_own_rules_alone(
    local_dg: DeepGym,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    left = agent()
    logs = {'artifacts': (HarborArtifact(source=f'{FOLDER}/out', exclude=('*.log',)),)}
    assert graded(local_dg, monkeypatch, left, logs)[0].passed
    packed = _inner(next(c for c in left.commands if f'["{FOLDER}", []]' in c))
    assert f"""pack '[["{FOLDER}", []]]' {FOLDER}/out > """ in packed

    folder = tmp_path.resolve() / 'artifacts'
    (folder / 'out').mkdir(parents=True)
    for name in ('out/answer.txt', 'out/run.log', 'note.txt'):
        (folder / name).write_text('x')
    blob = io.BytesIO()
    pack([(str(folder), ())], blob, [str(folder / 'out')])
    with tarfile.open(fileobj=io.BytesIO(blob.getvalue())) as archive:
        assert [Path(item.name).name for item in archive if item.isreg()] == ['note.txt']
    said = (
        f'Left by the agent: {str(folder)!r}: 1 file, 1 byte beside what the task declares there\n'
    )
    assert capsys.readouterr().err == said
