"""A build's own folder is in the home folder, which can be a link or lie on a network disk. Its
CLI gets real paths alone, as the sandbox of the agent's commands may have no link to them, and a
copy of the history that cannot be removed at once stops no build."""

import errno
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from deepgym.factory.build_store import remove_left_folders
from deepgym.factory.builder import build
from deepgym.factory.builder_git import HISTORY, source_history
from tests import test_builder

pytestmark = test_builder.pytestmark  # The host's CLI homes are the test's, as there.

_NOTES_ALL_IT_GETS = """import json, os, sys
from pathlib import Path
launchers = Path(os.environ['PATH'].split(os.pathsep)[0])
files = [*launchers.iterdir(), *filter(None, [os.environ.get('CLAUDE_ENV_FILE')])]
got = {'argv': sys.argv, 'env': dict(os.environ)}
got |= {str(file): Path(file).read_text() for file in files}
Path('got.json').write_text(json.dumps(got))
sys.exit(17)
"""


@pytest.mark.parametrize('target', ['real', '{}/real'], ids=['relative', 'absolute'])
@pytest.mark.parametrize('agent', ['claude', 'codex'])
def test_a_build_behind_a_link_names_no_path_through_it(
    agent: str, target: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real, home = tmp_path / 'real', tmp_path / 'home'
    (real / 'source').mkdir(parents=True)
    home.symlink_to(target.format(tmp_path))
    subprocess.run(['git', 'init', '-q', real / 'source'], check=True)
    (real / 'ca.pem').touch()
    (real / agent).write_text(f'#!{sys.executable}\n{_NOTES_ALL_IT_GETS}')
    (real / agent).chmod(0o755)
    monkeypatch.setenv('PATH', os.pathsep.join([str(real), os.environ['PATH']]))
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.delenv('DEEPGYM_BUILDS_DIR')
    monkeypatch.setenv('SSL_CERT_FILE', str(home / 'ca.pem'))
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'not-a-real-key')
    monkeypatch.setenv('OPENAI_API_KEY', 'not-a-real-key')

    with pytest.raises(ValueError, match='exited with code 17'):
        build(str(home / 'source'), agent, home / 'output', headless=True, mode='docker')

    got = json.loads((real / 'output/got.json').read_text())
    assert f'--git-dir={real}/.deepgym/builds/' in got['argv'][-1]
    assert got['env']['HOME'].startswith(f'{real}/.deepgym/builds/')
    assert agent == 'codex' or got['env']['SSL_CERT_FILE'] == str(real / 'ca.pem')
    assert str(home) not in json.dumps(got)


def test_a_copy_of_the_history_that_cannot_go_is_left_to_the_next_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As when NFS keeps a file that a process has open, or Finder adds one of its own."""
    repo, folder = tmp_path / 'repo', tmp_path / 'builds' / ('a' * 32)
    subprocess.run(['git', 'init', '-q', repo], check=True)
    folder.mkdir(parents=True)
    held = OSError(errno.ENOTEMPTY, 'Directory not empty')

    with monkeypatch.context() as patch, source_history(repo, folder) as history:
        patch.setattr(os, 'rmdir', Mock(side_effect=held))

    assert [*folder.iterdir()] == [history]
    remove_left_folders(folder.parent, f'{HISTORY}*')
    assert [*folder.iterdir()] == []
