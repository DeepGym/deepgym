"""Keep a build agent's commands off the host's logins and keys, home folder and neighbors.

On macOS with a fake home and no model, the real `codex sandbox` 0.177.1 refused `cat` on each
denied path and on files in a denied folder, and still ran deepgym new, Python and git in the
workspace and sent deepgym qa to the builder. The real Claude Code 2.1.346 refused a Python read
of each under ``denyRead``, and still ran deepgym new and Python and sent deepgym qa.
"""

import json
import sys
from pathlib import Path

import pytest

from deepgym.factory import builder_reads
from deepgym.factory.build_store import load_builds
from deepgym.factory.builder_reads import unreadable_paths
from tests import test_builder
from tests.test_builder import _install

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

source = test_builder.source  # The same fixture, bound here so pytest finds it by name.
pytestmark = test_builder.pytestmark  # The host's home is the test's folder, as there.

# Where a home folder keeps logins and keys: written out, so a path dropped from the code
# fails here.
_SECRETS = (
    '.ssh',
    '.aws',
    '.config/gcloud',
    '.config/gh',
    '.gnupg',
    '.netrc',
    '.git-credentials',
    '.docker',
    '.kube',
    '.npmrc',
    '.pypirc',
    'Library/Keychains',
    '.claude',
    '.claude.json',
    '.codex',
    '.azure',
    '.terraform.d/credentials.tfrc.json',
    '.vault-token',
    '.cargo/credentials.toml',
    '.cargo/credentials',
    '.m2/settings.xml',
    '.gradle/gradle.properties',
    '.config/rclone',
    '.config/git/credentials',
    '.zsh_history',
    '.zsh_sessions',
    '.bash_history',
    '.gemini',
    '.local/share/opencode',
    '.modal.toml',
    '.cache/huggingface/token',
    '.huggingface',
    '.config/github-copilot',
    '.pgpass',
    '.boto',
    '.s3cfg',
)
_REMOTE = 'https://example.com/source.py'


def _denied(agent: str, argv: list[str]) -> set[Path]:
    """The paths the CLI's sandbox arguments deny reads of."""
    if agent == 'codex':
        (profile,) = (arg for arg in argv if '.filesystem=' in arg)
        table = tomllib.loads(profile)['permissions']['deepgym_build']['filesystem']
        assert table.pop(':slash_tmp') == 'read'
        assert set(table.values()) == {'deny'}
        return {Path(path) for path in table}
    settings = json.loads(argv[argv.index('--settings') + 1])
    return {Path(path) for path in settings['sandbox']['filesystem']['denyRead']}


def _unreadable(workspace: Path, tmp_path: Path) -> tuple[Path, ...]:
    """The paths a build from a remote source in *workspace* keeps its commands from reading."""
    return unreadable_paths(workspace, tmp_path / 'b/home', _REMOTE, None, sys.executable, {})


@pytest.mark.parametrize('agent', ['claude', 'codex'])
def test_a_build_denies_its_commands_the_host_logins_keys_home_and_neighbors(
    agent: str, tmp_path: Path, source: Path, monkeypatch: pytest.MonkeyPatch, builds_dir: Path
) -> None:
    """Each listed login is denied though none exists yet, as one the CLI writes must be."""
    from deepgym.factory.builder import build

    _install(agent, source, 'crash', tmp_path, monkeypatch)
    host = (tmp_path / 'home').resolve()  # Without the fake CLI, whose folder stays readable.
    monkeypatch.setenv('HOME', str(host))
    workspace = host / 'projects' / 'ws'
    workspace.parent.mkdir(parents=True)
    for name in ('projects/.env', '.env', 'notes.txt'):
        (host / name).write_text('TOKEN=not-a-real-token\n')

    with pytest.raises(ValueError, match='exited with code 17'):
        build(str(source), agent, workspace, headless=True, mode='docker')

    (record,) = load_builds(builds_dir)
    logins = {builds_dir.resolve() / name / 'home' / 'auth.json' for name in (record.id, '*')}
    expected = {host / name for name in (*_SECRETS, '.env', 'notes.txt')} | logins
    argv = json.loads((workspace / 'argv.json').read_text())
    assert _denied(agent, argv) == expected | {host / 'projects' / '.env'}


@pytest.mark.parametrize('named', [True, False], ids=['CODEX_HOME', '~/.codex'])
def test_the_host_codex_home_is_denied_where_codex_keeps_it(
    named: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    codex = tmp_path / ('elsewhere/codex' if named else '.codex')
    if named:
        monkeypatch.setenv('CODEX_HOME', str(codex))
    workspace = tmp_path / 'ws'
    workspace.mkdir()

    unreadable = _unreadable(workspace, tmp_path)

    # ~/.codex too: a login may still be there when CODEX_HOME names another folder.
    assert {codex.resolve(), (tmp_path / '.codex').resolve()} <= set(unreadable)


@pytest.mark.parametrize('name', ['b[1]', 'b*x', 'b?x', 'b\\x'])
def test_claude_code_denies_each_path_as_it_is_written(name: str, tmp_path: Path) -> None:
    """Claude Code 2.1.346 reads [ ] * ? in a denyRead entry as a pattern, which still denied
    a read of the path itself under each builds folder name the Codex profile escapes. Escaped
    with a class or a backslash, as Codex needs, the entry no longer denied it."""
    from deepgym.factory.builder_sandbox import sandbox_args

    home = tmp_path / name / ('b' * 32) / 'home'
    unreadable = (tmp_path / 'c[1]', home / 'auth.json')
    claude = sandbox_args('claude', _REMOTE, 'docker', None, True, home, unreadable)
    settings = json.loads(claude[claude.index('--settings') + 1])
    expected = [f'{tmp_path.resolve() / name}/*/home/auth.json', *map(str, unreadable)]
    assert settings['sandbox']['filesystem']['denyRead'] == expected


def test_neighbors_are_denied_in_each_folder_up_to_and_in_the_home_folder(tmp_path: Path) -> None:
    """The folders themselves stay readable: git checks each folder on its way to the
    workspace, and a denied one stops it (Codex 0.177.1, macOS)."""
    projects = tmp_path / 'projects'
    workspace = projects / 'team' / 'ws'
    workspace.mkdir(parents=True)
    neighbors = [projects / 'team' / '.env', projects / 'team' / 'other', projects / 'notes.txt']
    neighbors[1].mkdir()
    for path in (neighbors[0], neighbors[2], tmp_path / 'diary.txt'):
        path.write_text('not a real secret\n')

    unreadable = _unreadable(workspace, tmp_path)

    assert {path.resolve() for path in [*neighbors, tmp_path / 'diary.txt']} <= set(unreadable)
    for path in (workspace, workspace.parent, projects, tmp_path):
        assert path.resolve() not in unreadable  # The chain itself and the home folder.
    assert all(path.is_relative_to(tmp_path.resolve()) for path in unreadable)


def test_each_path_is_named_once_and_where_a_link_leads(tmp_path: Path) -> None:
    """Codex refuses a profile that names a path twice (0.177.1: "invalid type ... expected
    struct FilesystemPermissionsToml"), and a read through a link reaches where it leads."""
    workspace = tmp_path / '.config' / 'ws'  # So .config/gh is a secret and a neighbor.
    workspace.mkdir(parents=True)
    (tmp_path / '.config' / 'gh').mkdir()
    (tmp_path / 'vault').mkdir()
    (tmp_path / '.ssh').symlink_to(tmp_path / 'vault')

    unreadable = _unreadable(workspace, tmp_path)

    assert len(set(unreadable)) == len(unreadable)
    assert {(tmp_path / '.config/gh').resolve(), (tmp_path / 'vault').resolve()} <= set(unreadable)
    assert tmp_path.resolve() / '.ssh' not in unreadable  # Named where the link leads.


def test_a_workspace_outside_the_home_folder_has_no_neighbors_denied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('HOME', str(tmp_path / 'home'))
    workspace = tmp_path / 'elsewhere' / 'ws'
    workspace.mkdir(parents=True)
    notes = workspace.parent / 'notes.txt'
    notes.write_text('not a real secret\n')

    unreadable = _unreadable(workspace, tmp_path)

    assert notes.resolve() not in unreadable
    assert (tmp_path / 'home/.ssh').resolve() in unreadable


def test_what_the_build_runs_on_stays_readable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each thing a build needs is its own neighbor of the workspace, beside one that is not.
    A link is denied where it leads, so a link to one of them stays readable."""
    projects = tmp_path / 'projects'
    needed = {
        name: projects / name
        for name in ('venv', 'python', 'package', 'git', 'cli', 'history', 'lib', 'builds')
    }
    for folder in needed.values():
        folder.mkdir(parents=True)
    workspace = projects / 'ws'
    workspace.mkdir()
    (projects / 'neighbor').mkdir()
    (projects / 'link').symlink_to(needed['venv'])
    monkeypatch.setattr('sys.prefix', str(needed['venv']))
    monkeypatch.setattr('sys.base_prefix', str(needed['python']))
    package = needed['package'] / 'deepgym' / 'factory' / 'builder_reads.py'
    monkeypatch.setattr(builder_reads, '__file__', str(package))
    git = needed['git'] / 'bin' / 'git'
    monkeypatch.setattr(builder_reads, 'programs', lambda binary: {'git': str(git)})
    local = needed['lib'] / 'src.py'
    home = needed['builds'] / 'b' / 'home'

    unreadable = unreadable_paths(
        workspace, home, str(local), needed['history'], str(needed['cli'] / 'bin' / 'codex'), {}
    )

    assert (projects / 'neighbor').resolve() in unreadable  # The folder's other entries are.
    for path in (*needed.values(), workspace, projects / 'link'):
        assert not any(path.resolve().is_relative_to(denied) for denied in unreadable), path


def test_a_program_outside_a_bin_folder_stays_readable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A git found directly in a folder beside the workspace, not in a bin folder of one."""
    projects = tmp_path / 'projects'
    (projects / 'ws').mkdir(parents=True)
    git = projects / 'tools' / 'git'
    git.parent.mkdir()
    git.write_text('')
    monkeypatch.setattr(builder_reads, 'programs', lambda binary: {'git': str(git)})

    assert (projects / 'tools').resolve() not in _unreadable(projects / 'ws', tmp_path)


def test_a_needed_path_reached_through_a_link_stays_readable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """This Python's environment and a program, each reached through a link outside the
    folders walked, lead to folders beside the workspace."""
    projects = tmp_path / 'projects'
    (projects / 'ws').mkdir(parents=True)
    (projects / 'venv').mkdir()
    git = projects / 'tools' / 'bin' / 'git'
    git.parent.mkdir(parents=True)
    git.write_text('')
    (tmp_path / 'venv-link').symlink_to(projects / 'venv')
    (tmp_path / 'bin').mkdir()
    (tmp_path / 'bin' / 'git').symlink_to(git)
    monkeypatch.setattr('sys.prefix', str(tmp_path / 'venv-link'))
    linked = str(tmp_path / 'bin' / 'git')
    monkeypatch.setattr(builder_reads, 'programs', lambda binary: {'git': linked})

    unreadable = _unreadable(projects / 'ws', tmp_path)

    for needed in (projects / 'venv', projects / 'tools'):
        assert needed.resolve() not in unreadable, needed


def test_neighbors_are_denied_when_the_home_folder_is_reached_through_a_link(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = tmp_path / 'real-home'
    workspace = real / 'projects' / 'ws'
    workspace.mkdir(parents=True)
    (real / 'projects' / '.env').write_text('TOKEN=not-a-real-token\n')
    (tmp_path / 'home-link').symlink_to(real)
    monkeypatch.setenv('HOME', str(tmp_path / 'home-link'))

    assert (real / 'projects' / '.env').resolve() in _unreadable(workspace, tmp_path)


@pytest.mark.usefixtures('builds_dir')
def test_the_certificate_files_a_claude_code_build_gets_stay_readable(
    tmp_path: Path, source: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The build passes Claude Code the certificate files the host's Claude Code trusts, and
    its commands get them too, so each stays readable beside the workspace."""
    from deepgym.factory.builder import build

    _install('claude', source, 'crash', tmp_path, monkeypatch)
    projects = tmp_path / 'projects'
    for name, folder in (('NODE_EXTRA_CA_CERTS', 'node-certs'), ('SSL_CERT_FILE', 'certs')):
        (projects / folder).mkdir(parents=True)
        (projects / folder / 'ca.pem').write_text('not a real certificate\n')
        monkeypatch.setenv(name, str(projects / folder / 'ca.pem'))
    (projects / 'other').mkdir()

    with pytest.raises(ValueError, match='exited with code 17'):
        build(str(source), 'claude', projects / 'ws', headless=True, mode='docker')

    denied = _denied('claude', json.loads((projects / 'ws' / 'argv.json').read_text()))
    assert (projects / 'other').resolve() in denied
    assert not {(projects / 'node-certs').resolve(), (projects / 'certs').resolve()} & denied
