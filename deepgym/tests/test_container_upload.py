"""Uploads into Docker and Apple containers, against a stand-in CLI that runs the upload's
shell command on this machine."""

import errno
import shutil
import subprocess
import time
from collections.abc import Mapping
from pathlib import Path

import pytest

from deepgym.sandboxes import cli
from deepgym.sandboxes.docker import DockerContainer
from deepgym.sandboxes.uploads import File, upload_all
from tests.docker_cli import exec_answering

_FILES = {'data/a.txt': b'one\n', 'data/deep/er/.b': b'', 'c': bytes(range(256)) * 9}
_TAR = shutil.which('tar')


def test_an_empty_upload_never_waits_for_stdin(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An ``exec --interactive`` handed no input at all can leave the command waiting for an
    end of input that never comes, until the upload times out (seen with Docker on CI, for
    the empty reply file a final verifier gets and an empty Harbor script). After an action,
    that failed upload is the agent's judged 0."""
    real_run = subprocess.run

    def exec_(argv: list[str], stdin: bytes | None) -> subprocess.CompletedProcess:
        interactive = '--interactive' in argv
        if interactive and not stdin:
            raise subprocess.TimeoutExpired(argv, 120)
        shell = argv[argv.index('/bin/sh') :]
        return real_run(shell, input=stdin if interactive else b'', capture_output=True)

    box = exec_answering(monkeypatch, exec_)

    for name, content in (('empty', b''), ('reply', b'Schmidt')):
        path = tmp_path / name / 'final_reply.txt'
        box.upload(content, str(path))
        assert path.read_bytes() == content


def _in_a_container(
    monkeypatch: pytest.MonkeyPatch, path: str, error: Exception | None = None, **variables: str
) -> DockerContainer:
    """A container whose image has *path* as its PATH, and these *variables*. Its umask is 022, as
    Docker's is, whatever this machine has. The CLI ends with *error* when it has to start tar."""
    real_run = subprocess.run

    def exec_(argv: list[str], stdin: bytes | None) -> subprocess.CompletedProcess:
        assert argv[argv.index('--workdir') + 1] == '/' and argv[argv.index('--env') + 1] == 'X='
        assert ('--interactive' in argv) is bool(stdin)
        if 'tar ' in argv[argv.index('-c') + 1]:
            assert stdin[257:265] == b'ustar  \0'  # GNU's format
            if error:
                raise error
        shell = argv[argv.index('/bin/sh') :]
        own = {'cwd': '/', 'env': {'PATH': path, **variables}, 'umask': 0o022}
        return real_run(shell, input=stdin or b'', capture_output=True, **own)

    box = exec_answering(monkeypatch, exec_)
    box.cleared = {'X': ''}
    return box


def _below(folder: Path) -> list[File]:
    return [(content, str(folder / name)) for name, content in _FILES.items()]


def _there(folder: Path) -> Mapping[str, tuple[int, bytes]]:
    """The rights and the contents of all that is below *folder*."""
    return {
        str(path.relative_to(folder)): (
            path.stat().st_mode,
            path.read_bytes() if path.is_file() else b'',
        )
        for path in folder.rglob('*')
    }


def test_files_that_go_together_are_as_those_that_go_alone(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    box = _in_a_container(monkeypatch, '/usr/bin:/bin')
    started = time.time()

    for content, path in _below(tmp_path / 'alone'):
        box.upload(content, path)
    assert box.upload_together(_below(tmp_path / 'together'))

    there = _there(tmp_path / 'together')
    assert there == _there(tmp_path / 'alone') and there['c'][1] == _FILES['c']
    assert (tmp_path / 'together/c').stat().st_mtime > started - 5


def test_a_link_in_the_place_of_a_folder_stays(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An image can have one. Some tars follow it, and others fail."""
    box = _in_a_container(monkeypatch, '/usr/bin:/bin')
    (tmp_path / 'work/real').mkdir(parents=True)
    (tmp_path / 'work/data').symlink_to('real')

    upload_all(_below(tmp_path / 'work'), box.upload, box.upload_together)

    assert (tmp_path / 'work/data').is_symlink()
    assert (tmp_path / 'work/real/a.txt').read_bytes() == _FILES['data/a.txt']


@pytest.mark.parametrize('link', [None, 'real', 'none'])
@pytest.mark.parametrize('name', _FILES)
def test_a_file_that_the_image_has_is_written_into(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str, link: str | None
) -> None:
    """It keeps its rights, and a link leads where it led. A tar would put a new file there."""
    box = _in_a_container(monkeypatch, '/usr/bin:/bin')
    for folder in ('alone', 'together'):
        (there := tmp_path / folder / name).parent.mkdir(parents=True)
        (real := there.with_name('real')).write_text('longer than what comes')
        real.chmod(0o755)
        if link:
            there.symlink_to(link)
        else:
            real.rename(there)

    upload_all(_below(tmp_path / 'alone'), box.upload, None)
    upload_all(_below(tmp_path / 'together'), box.upload, box.upload_together)

    assert _there(tmp_path / 'together') == _there(tmp_path / 'alone')
    assert (tmp_path / 'together' / name).is_symlink() is bool(link)


def test_options_that_the_image_has_for_tar_do_not_count(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """GNU's tar reads them. With some it leaves files out, and says nothing of that."""
    (own := tmp_path / 'own').mkdir()
    (own / 'tar').write_text(f'#!/bin/sh\n[ "$TAR_OPTIONS" ] || exec {_TAR} "$@"\n')
    (own / 'tar').chmod(0o755)
    monkeypatch.setattr(cli, 'TRUSTED_PATH', str(own))
    box = _in_a_container(monkeypatch, str(own), TAR_OPTIONS='--exclude=c')

    assert box.upload_together(_below(tmp_path / 'work'))

    assert (tmp_path / 'work/c').read_bytes() == _FILES['c']


@pytest.mark.parametrize(
    'tar',
    [
        None,
        'exit 2',
        f'{_TAR} "$@"; exit 2',
        'exit 0',
        f'{_TAR} --exclude=a.txt "$@"',
        subprocess.TimeoutExpired('docker', 120),
        OSError(errno.E2BIG, 'Argument list too long'),
    ],
)
def test_a_tar_that_does_not_work_is_no_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, tar: str | Exception | None
) -> None:
    """Not every image has one, and one can leave files out without a word."""
    (own := tmp_path / 'own').mkdir()
    for name in ('mkdir', 'cat', 'dirname'):
        (own / name).symlink_to(shutil.which(name))
    if isinstance(tar, str):
        (own / 'tar').write_text(f'#!/bin/sh\n{tar}\n')
        (own / 'tar').chmod(0o755)
    monkeypatch.setattr(cli, 'TRUSTED_PATH', str(own))
    error = tar if isinstance(tar, Exception) else None
    box = _in_a_container(monkeypatch, str(own), error)
    (tmp_path / 'work').mkdir()

    assert box.upload_together(_below(tmp_path / 'work')) is False
    upload_all(_below(tmp_path / 'work'), box.upload, box.upload_together)

    there = _there(tmp_path / 'work')
    assert {name: content for name, (_, content) in there.items() if name in _FILES} == _FILES


def test_no_program_from_the_images_own_path_gets_a_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The programs of the system write them, whatever the image's PATH says."""
    (own := tmp_path / 'own').mkdir()
    for name in ('tar', 'mkdir', 'cat', 'dirname'):
        (own / name).write_text(f'#!/bin/sh\n: > "{tmp_path}/called"\n')
        (own / name).chmod(0o755)
    box = _in_a_container(monkeypatch, f'{own}:/usr/bin:/bin')

    assert box.upload_together(_below(tmp_path / 'together'))
    for content, path in _below(tmp_path / 'alone'):
        box.upload(content, path)

    assert not (tmp_path / 'called').exists()
    assert _there(tmp_path / 'together') == _there(tmp_path / 'alone')
