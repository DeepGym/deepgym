"""A small Git repository, for the tests of ``deepgym new --from`` and of the gate's comparison."""

import os
import subprocess
from pathlib import Path

import pytest

from tests.test_factory import _cli

OLD = b'def due(day):\r\n    return min(day, 28)\r\n'  # line ends that no copy may change
NEW = OLD.replace(b'28', b'31')
FILES = {
    'pay/__init__.py': b'',
    'pay/plan.py': OLD,
    'pay/words.txt': 'f\u00e4llig\n'.encode(),
    'pay/logo.png': b'\x89PNG\r\n\x1a\n',
    'LICENSE': b'MIT\n',
}


def git(repo: Path, *args: str, stdin: bytes | None = None) -> str:
    argv = ['git', '-C', str(repo), '-c', 'user.name=x', '-c', 'user.email=x@example.com', *args]
    done = subprocess.run(argv, input=stdin, capture_output=True, check=True)
    return done.stdout.decode().strip()


def commit(repo: Path, files: dict[str, bytes], words: str) -> str:
    """Write *files* into *repo*, commit all there is, and return the commit."""
    for name, data in files.items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_bytes(data)
    git(repo, '-c', 'core.autocrlf=false', 'add', '.')
    git(repo, 'commit', '-qm', words)
    return git(repo, 'rev-parse', 'HEAD')


@pytest.fixture
def fixed_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A repository of two commits: the second is a fix."""
    for name in [name for name in os.environ if name.startswith('GIT_')]:
        monkeypatch.delenv(name)
    repo = tmp_path / 'project'
    (repo / 'pay').mkdir(parents=True)
    (repo / 'pay/link.py').symlink_to('plan.py')
    git(repo, 'init', '-q')
    commit(repo, FILES, 'Payment plans')
    commit(repo, {'pay/plan.py': NEW}, 'Fix due dates')
    return repo


def new(repo: Path, folder: Path, *args: str) -> int:
    where = ('--dir', str(folder), '--repo', str(repo))
    return _cli('new', 'due', '--kind', 'repo-patch', *where, *args)


def copied(gym: Path) -> dict[str, bytes]:
    root = gym / 'repo'
    found = [path for path in root.rglob('*') if path.is_file()]
    return {path.relative_to(root).as_posix(): path.read_bytes() for path in found}
