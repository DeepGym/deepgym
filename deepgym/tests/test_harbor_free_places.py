"""Outputs of a Harbor task outside the work directory: root puts one in place where the clean
image has nothing, and what the image has there is the solver's to change or nobody's."""

import io
import json
import os
import pwd
import shlex
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest

from deepgym.harbor.artifacts import free, install, pack
from deepgym.harbor.task import HARNESS_PATHS
from deepgym.sandboxes import ExecResult
from deepgym.session import _AGENT_USER, _FREE, GraderSetupError, SandboxBackend
from tests.harbor_folder_support import failing
from tests.test_harbor_isolation import _AS_AGENT, _box, _index, _inner

WARNING = 'mesg: ttyname failed: Inappropriate ioctl for device\n'


def _image(root: Path) -> Path:
    """The files of a clean image."""
    for folder in ('empty', 'full', 'real'):
        (root / folder).mkdir()
    (root / 'full/kept').write_text('kept')
    (root / 'link').symlink_to(root / 'real', target_is_directory=True)
    (root / 'dangling').symlink_to(root / 'nowhere')
    return root


@pytest.mark.parametrize(
    ('place', 'expected'),
    [
        ('answer.txt', True),
        ('new/deep/answer.txt', True),
        ('full/answer.txt', True),
        ('empty', True),
        ('full/kept', False),
        ('full', False),
        ('link', False),
        ('link/answer.txt', False),
        ('dangling', False),
        ('dangling/answer.txt', False),
    ],
)
def test_a_place_is_free_where_the_image_has_nothing(
    tmp_path: Path, place: str, expected: bool
) -> None:
    path = str(_image(tmp_path.resolve()) / place)
    assert free([(path, ['*.log'])]) == ([path] if expected else [])


def _installs(command: str) -> list[tuple[bool, list[str]]]:
    """Each install in *command*: whether the solver runs it, and the places."""
    words, found, begin = shlex.split(command), [], 0
    for i, word in enumerate(words):
        if word == 'install':
            places = [place for place, _ in json.loads(words[i + 1])]
            found.append((_AS_AGENT in ' '.join(words[begin:i]), places))
        begin = i + 2 if word in ('unpack', 'install') else begin
    return found


def test_root_installs_in_free_places_and_the_solver_over_what_the_image_has() -> None:
    box = _box((_FREE, f'Welcome\n{_FREE}["/out/an swer.txt", "/tmp/repo"]\n{WARNING}'))
    backend = SandboxBackend(box, '/app', own_workdir=False, reserved=HARNESS_PATHS)
    places = ['/out/an swer.txt', '/data/kept', '/app/result', '/tmp/repo', '/logs/artifacts/x']
    backend.restore_workdir(
        b'tgz', artifacts=[(place, []) for place in places], artifact_workdir='/app'
    )
    looked = _index(box, _FREE)
    asked = shlex.split(_inner(box.commands[looked]))
    assert [place for place, _ in json.loads(asked[-1])] == [places[0], places[1], places[3]]
    assert _AS_AGENT not in ' '.join(asked)
    assert box.uploads and looked == len(box.commands) - 2  # before the archive is there
    assert _installs(_inner(box.commands[-1])) == [
        (True, ['/data/kept']),
        (False, ['/app/result', '/logs/artifacts/x', '/out/an swer.txt', '/tmp/repo']),
    ]


def test_an_image_is_not_searched_for_outputs_in_the_work_directory() -> None:
    box = _box()
    backend = SandboxBackend(box, '/app', own_workdir=False, reserved=HARNESS_PATHS)
    backend.restore_workdir(b'tgz', artifacts=[('/app/result', [])], artifact_workdir='/app')
    assert not any(_FREE in command for command in box.commands)


class Machine:
    """Runs the commands of a restore here, in place of a sandbox. Its image says something in
    *front* of what each command prints, and *behind* it."""

    def __init__(self, front: str, behind: str) -> None:
        self.front, self.behind = front, behind
        self.commands: list[str] = []

    def exec(self, command: str, **options: object) -> ExecResult:
        self.commands.append(command)
        done = subprocess.run(
            ['/bin/sh', '-c', command], cwd=options['cwd'], capture_output=True, text=True
        )
        return ExecResult(done.returncode, self.front + done.stdout + done.stderr + self.behind)

    def upload(self, content: bytes, path: str) -> None:
        Path(path).write_bytes(content)


@pytest.fixture
def restored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., tuple[Path, str]]:
    """Restore *outputs* on a machine with the files of :func:`_image` and an empty work
    directory, ``work``. The agent left the files *left*, each with its own name in it, and
    its commands start with *as_agent*. Returns the root folder of that machine and its last
    command."""

    def restore(
        outputs: Sequence[str],
        left: Sequence[str],
        front: str = '',
        behind: str = '',
        as_agent: str = '',
    ) -> tuple[Path, str]:
        root, staging = tmp_path.resolve() / 'machine', tmp_path / 'staging'
        staging.mkdir()
        artifacts = [(str(root / name), ()) for name in outputs]
        for name in left:
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(name)
        blob = io.BytesIO()
        pack(artifacts, blob)
        root.rename(tmp_path / 'the-agents')
        root.mkdir()
        (_image(root) / 'work').mkdir()
        backend = SandboxBackend(_box(), '/app', own_workdir=False, reserved=HARNESS_PATHS)
        monkeypatch.setattr('deepgym.session._STAGING_DIR', str(staging))
        monkeypatch.setattr('deepgym.session._AGENT_USER', pwd.getpwuid(os.getuid()).pw_name)
        monkeypatch.setattr(backend, '_as_agent', as_agent)
        monkeypatch.setattr(backend, '_agent_drop', '')
        monkeypatch.setattr(backend, '_sandbox', machine := Machine(front, behind))
        backend.restore_workdir(
            blob.getvalue(), artifacts=artifacts, artifact_workdir=str(root / 'work')
        )
        assert not list(staging.iterdir())
        return root, machine.commands[-1]

    return restore


def test_the_outputs_arrive_with_the_folders_on_the_way_and_no_others(
    restored: Callable[..., tuple[Path, str]],
) -> None:
    outputs = ['new/deep/answer.txt', 'empty', 'full/kept', 'missing/other.txt', 'work/result']
    left = ['new/deep/answer.txt', 'empty/inner/a.txt', 'full/kept', 'work/result']
    root, last = restored(outputs, left)
    assert [(root / name).read_text() for name in left] == left
    assert not (root / 'missing').exists()
    solvers, roots = [places for _, places in _installs(_inner(last))]
    assert solvers == [str(root / 'full/kept')]
    assert roots == [str(root / name) for name in (outputs[4], *outputs[:2], outputs[3])]


@pytest.mark.parametrize('output', ['work/result', 'new/answer.txt', 'full/kept'])
def test_they_arrive_where_deepgym_cuts_the_network_off(
    restored: Callable[..., tuple[Path, str]], output: str
) -> None:
    """The agent has a mount namespace of its own there, and joining it moves a command to /."""
    root, _ = restored([output], [output], as_agent='sh -c \'cd / && exec "$@"\' sh')
    assert (root / output).read_text() == output


@pytest.mark.parametrize('output', ['work/result', 'new/answer.txt'])
@pytest.mark.parametrize(
    ('front', 'behind'), [('Welcome\n', ''), ('Welcome to ', ''), ('', WARNING)]
)
def test_an_image_may_greet_and_warn(
    restored: Callable[..., tuple[Path, str]], output: str, front: str, behind: str
) -> None:
    root, _ = restored([output], [output], front, behind)
    assert (root / output).read_text() == output


@pytest.mark.skipif(os.geteuid() == 0, reason='root may change every file')
@pytest.mark.parametrize('left', [True, False])
def test_what_only_root_may_change_is_refused_with_what_to_declare(
    tmp_path: Path, left: bool
) -> None:
    root = _image(tmp_path.resolve())
    place, stage = root / 'full/kept', tmp_path / 'stage'
    if left:
        (stage / place.relative_to('/')).parent.mkdir(parents=True)
        (stage / place.relative_to('/')).write_text('changed')
    place.parent.chmod(0o555)
    try:
        with pytest.raises(ValueError) as refused:
            install([(str(place), ())], stage)
    finally:
        place.parent.chmod(0o755)
    assert f"Permission denied: '{place}'. The tests' image has files of its own at" in str(
        refused.value
    )
    assert 'a place in the work directory or in /logs/artifacts' in str(refused.value)
    assert place.read_text() == 'kept'


@pytest.mark.parametrize(
    ('output', 'prepared'),
    [
        ('/app/result', ExecResult(1, 'No space left on device')),
        ('/out/result', ExecResult(1, 'No space left on device')),
        ('/out/result', ExecResult(0, 'Welcome')),  # and not a word on what is free
    ],
)
def test_a_grader_that_fails_its_preparation_never_gets_the_archive(
    output: str, prepared: ExecResult
) -> None:
    box = _box()
    backend = SandboxBackend(box, '/app', own_workdir=False, reserved=HARNESS_PATHS)
    failing(box, f'install -d -m 700 -o {_AGENT_USER}', prepared)
    with pytest.raises(GraderSetupError, match=f'Failed to prepare {output}: {prepared.output}'):
        backend.restore_workdir(b'tgz', artifacts=[(output, [])], artifact_workdir='/app')
    assert not box.uploads
