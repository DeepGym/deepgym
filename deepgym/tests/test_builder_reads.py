"""A build's commands read nothing at first, then only the build's own files and what it runs
on, and in those no login or key of the host's. The real CLIs: test_builder_reads_cli.py.
"""

import json
import os
import sys
from pathlib import Path

import pytest

from deepgym.factory import builder_reads
from deepgym.factory.build_store import load_builds
from deepgym.factory.builder_reads import readable_paths, unreadable_paths
from deepgym.factory.builder_system import system_paths
from tests import test_builder
from tests.test_builder import _install
from tests.test_builder_commands import _launch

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


def codex_profile(argv: list[str], table: str = 'filesystem') -> dict[str, object]:
    """The *table* of the permission profile in a Codex build's arguments."""
    (profile,) = (arg for arg in argv if f'.{table}=' in arg)
    return tomllib.loads(profile)['permissions']['deepgym_build'][table]


def claude_reads(argv: list[str]) -> dict[str, list[str]]:
    """The read rules of the sandbox in a Claude Code build's arguments."""
    return json.loads(argv[argv.index('--settings') + 1])['sandbox']['filesystem']


@pytest.mark.parametrize('agent', ['claude', 'codex'])
def test_a_build_denies_every_read_then_allows_its_own_files(
    agent: str, tmp_path: Path, source: Path, monkeypatch: pytest.MonkeyPatch, builds_dir: Path
) -> None:
    """Each listed login is denied though none exists yet, as one the CLI writes must be."""
    from deepgym.factory.builder import build

    _install(agent, source, 'crash', tmp_path, monkeypatch)
    host = (tmp_path / 'home').resolve()  # Apart from the stand-in CLI, which is readable.
    monkeypatch.setenv('HOME', str(host))
    workspace = host / 'projects' / 'ws'
    workspace.parent.mkdir(parents=True)

    with pytest.raises(ValueError, match='exited with code 17'):
        build(str(source), agent, workspace, headless=True, mode='docker')

    (record,) = load_builds(builds_dir)
    folder = builds_dir.resolve() / record.id
    argv = json.loads((workspace / 'argv.json').read_text())
    denied = [
        f'{builds_dir.resolve()}/*/home/auth.json',
        *(str(host / name) for name in _SECRETS),
        str(folder / 'home' / 'auth.json'),
    ]
    if agent == 'claude':
        rules = claude_reads(argv)
        assert rules['denyRead'] == ['/', *denied]
        count = len(system_paths())
        system, allowed = rules['allowRead'][:count], rules['allowRead'][count:]
        assert system == list(system_paths())
        temp = Path(allowed[-1])  # Claude Code's own: see test_builder_temp.py.
        assert temp.parent == Path('/tmp').resolve() and temp.name.startswith('dgb-')
        env = json.loads((workspace / 'env.json').read_text())
        assert env['CLAUDE_CODE_TMPDIR'] == str(temp)
    else:
        table = codex_profile(argv)
        assert list(table)[:3] == [':root', ':minimal', ':slash_tmp']
        assert [table.pop(key) for key in (':root', ':minimal', ':slash_tmp')] == [
            'deny',
            'read',
            'deny',
        ]
        allowed = [path for path, rule in table.items() if rule == {'.': 'read'}]
        assert [path for path in table if path not in allowed] == denied
    own = [workspace, folder / 'bin', folder / 'home/.gitconfig', folder / 'home/.config/git']
    assert allowed[:4] == list(map(str, own))
    assert not [path for path in allowed if workspace.parent.is_relative_to(path)]


def test_a_claude_code_build_on_linux_names_no_link_that_a_folder_shows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bare_host: Path, builds_dir: Path
) -> None:
    """bwrap mounts on no link, so no command would start (test_builder_reads_links.py)."""
    venv = tmp_path / 'venv'
    (venv / 'bin').mkdir(parents=True)
    link = venv / 'bin' / 'python'
    link.symlink_to('/usr/bin/env')
    monkeypatch.setattr('deepgym.factory.builder_steps.readable_paths', lambda *_: (venv, link))
    (tmp_path / 'source.py').touch()
    argv = _launch('claude', str(tmp_path / 'source.py'), tmp_path, monkeypatch, headless=True)
    allowed = claude_reads(argv)['allowRead']
    assert str(venv) in allowed and str(link) not in allowed


def test_a_build_reads_its_own_files_and_what_it_runs_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each path once, where its links lead: the Python by its environment's link too, which
    Claude Code follows when a command starts that Python again."""
    names = ('ws', 'source', 'history', 'package/deepgym/factory', 'venv/bin', 'python/bin')
    names += ('tools', 'certs')
    made = {name: tmp_path / name for name in names}
    for folder in made.values():
        folder.mkdir(parents=True)
    (made['certs'] / 'ca.pem').write_text('not a real certificate\n')
    (made['tools'] / 'git').write_text('')
    (made['tools'] / 'cli').write_text('')
    (made['python/bin'] / 'python3').write_text('')
    (made['venv/bin'] / 'python').symlink_to(made['python/bin'] / 'python3')
    package = made['package/deepgym/factory'] / 'builder_reads.py'
    monkeypatch.setattr(builder_reads, '__file__', str(package))
    monkeypatch.setattr(sys, 'prefix', str(tmp_path / 'venv'))
    monkeypatch.setattr(sys, 'base_prefix', str(tmp_path / 'python'))
    monkeypatch.setattr(sys, 'executable', str(made['venv/bin'] / 'python'))
    git = str(made['tools'] / 'git')
    monkeypatch.setattr(builder_reads, 'programs', lambda binary: {'git': git})
    monkeypatch.setattr(builder_reads, 'selected_tools', lambda: [Path('/selected')])
    monkeypatch.setattr(builder_reads, 'system_libraries', lambda: [Path('/libraries')])
    env = {'SSL_CERT_FILE': str(made['certs'] / 'ca.pem'), 'NODE_EXTRA_CA_CERTS': ''}
    home = tmp_path / 'builds' / 'b' / 'home'

    readable = readable_paths(
        made['ws'], home, str(made['source']), made['history'], str(made['tools'] / 'cli'), env
    )

    real = tmp_path.resolve()
    own = ('builds/b/bin', 'builds/b/home/.gitconfig', 'builds/b/home/.config/git', 'package')
    runs = ('venv', 'python', 'venv/bin/python', 'python/bin/python3', 'tools/git', 'tools/cli')
    assert readable == (
        real / 'ws',
        *(real / name for name in own),
        *(real / name for name in ('certs/ca.pem', 'history', 'source')),
        *(real / name for name in runs),
        *(Path('/selected'), Path('/libraries')),
    )


@pytest.mark.parametrize('entry', ['.', './', 'project/', 'linked', ''])
def test_no_folder_that_pythonpath_or_a_pth_file_adds_is_readable(
    entry: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DeepGym started in the home folder with PYTHONPATH as written, which site leaves in
    sys.path absolute from there, links kept and with no trailing /, and with a flat project
    and the home folder that .pth files of editable installs add. None of them opens, nor
    anything in them such as the project's .env. Python's own folders and DeepGym's do."""
    home = tmp_path / 'home'
    (home / 'project').mkdir(parents=True)
    (home / 'linked').symlink_to(home / 'project')
    flat = home / 'projects' / 'flat'
    flat.mkdir(parents=True)
    (flat / '.env').write_text('made-up\n')
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.chdir(home)
    monkeypatch.setenv('PYTHONPATH', entry)
    added = [os.path.abspath(entry), str(flat), str(home)]

    with monkeypatch.context() as imports:  # Only for the call: pytest imports on a failure.
        imports.setattr(sys, 'path', [sys.path[0], *added, *sys.path[1:]])
        readable = readable_paths(
            tmp_path / 'ws', tmp_path / 'b' / 'home', _REMOTE, None, sys.executable, {}
        )

    real = home.resolve()
    assert [path for path in readable if path == real or path.is_relative_to(real)] == []
    package = Path(builder_reads.__file__).parents[2]
    pythons = [Path(os.path.realpath(path)) for path in (sys.prefix, sys.base_prefix, package)]
    assert all(any(path.is_relative_to(allowed) for allowed in readable) for path in pythons)


def test_a_local_source_is_read_where_its_link_leads_and_a_remote_one_adds_none(
    tmp_path: Path,
) -> None:
    """Claude Code allows a link's own entry, not where it leads (2.1.346)."""
    (tmp_path / 'source').mkdir()
    (tmp_path / 'link').symlink_to(tmp_path / 'source')
    workspace, home = tmp_path / 'ws', tmp_path / 'b' / 'home'
    local = readable_paths(workspace, home, str(tmp_path / 'link'), None, sys.executable, {})

    remote = readable_paths(workspace, home, _REMOTE, None, sys.executable, {})

    assert [path for path in local if path not in remote] == [tmp_path.resolve() / 'source']


def test_the_host_logins_and_keys_stay_denied_inside_a_readable_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each once: Codex refuses a profile that names a path twice (0.177.1), as the default
    Codex home is also one of the logins."""
    monkeypatch.setenv('HOME', str(tmp_path / 'host'))
    home = tmp_path / 'b' / 'home'

    real = tmp_path.resolve()
    expected = [*(real / 'host' / name for name in _SECRETS), real / 'b/home/auth.json']
    assert unreadable_paths(home, os.devnull) == tuple(expected)


@pytest.mark.parametrize('named', [True, False], ids=['CODEX_HOME', '~/.codex'])
def test_the_host_codex_home_is_denied_where_codex_keeps_it(
    named: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    codex = tmp_path / ('elsewhere/codex' if named else '.codex')
    if named:
        monkeypatch.setenv('CODEX_HOME', str(codex))

    unreadable = unreadable_paths(tmp_path / 'b' / 'home', os.devnull)

    # ~/.codex too: a login may still be there when CODEX_HOME names another folder.
    assert {codex.resolve(), (tmp_path / '.codex').resolve()} <= set(unreadable)


def test_a_login_reached_through_a_link_is_denied_where_it_leads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A read through ~/.config/gh or CODEX_HOME reaches where the link leads."""
    home, vault = tmp_path / 'home', tmp_path / 'vault'
    (home / '.config').mkdir(parents=True)
    (vault / 'gh').mkdir(parents=True)
    (vault / 'codex').mkdir()
    (home / '.config/gh').symlink_to(vault / 'gh')
    (tmp_path / 'codex-link').symlink_to(vault / 'codex')
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.setenv('CODEX_HOME', str(tmp_path / 'codex-link'))

    unreadable = unreadable_paths(tmp_path / 'b' / 'home', os.devnull)

    assert {(vault / 'gh').resolve(), (vault / 'codex').resolve()} <= set(unreadable)


@pytest.mark.parametrize('name', ['b[1]', 'b*x', 'b?x', 'b\\x'])
def test_claude_code_denies_each_path_as_it_is_written(name: str, tmp_path: Path) -> None:
    """Claude Code 2.1.346 reads [ ] * ? in a denyRead entry as a pattern, which still denied
    a read of the path itself under each builds folder name the Codex profile escapes. Escaped
    with a class or a backslash, as Codex needs, the entry no longer denied it."""
    from deepgym.factory.builder_sandbox import sandbox_args

    home = tmp_path / name / ('b' * 32) / 'home'
    unreadable = (tmp_path / 'c[1]', home / 'auth.json')
    claude = sandbox_args(
        'claude', _REMOTE, 'docker', True, home, (), unreadable, workspace=tmp_path
    )
    expected = ['/', f'{tmp_path.resolve() / name}/*/home/auth.json', *map(str, unreadable)]
    assert claude_reads(claude)['denyRead'] == expected


@pytest.mark.usefixtures('builds_dir')
def test_the_certificate_files_a_claude_code_build_gets_stay_readable(
    tmp_path: Path, source: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The build passes Claude Code the certificate files the host's Claude Code trusts, and
    its commands get them too: each file is readable, not the folder that holds it."""
    from deepgym.factory.builder import build

    _install('claude', source, 'crash', tmp_path, monkeypatch)
    projects = tmp_path / 'projects'
    certificates = [projects / 'node-certs' / 'ca.pem', projects / 'certs' / 'ca.pem']
    for name, path in zip(('NODE_EXTRA_CA_CERTS', 'SSL_CERT_FILE'), certificates, strict=True):
        path.parent.mkdir(parents=True)
        path.write_text('not a real certificate\n')
        monkeypatch.setenv(name, str(path))

    with pytest.raises(ValueError, match='exited with code 17'):
        build(str(source), 'claude', projects / 'ws', headless=True, mode='docker')

    allowed = claude_reads(json.loads((projects / 'ws' / 'argv.json').read_text()))['allowRead']
    assert {str(path.resolve()) for path in certificates} <= set(allowed)
    assert not {str(path.parent.resolve()) for path in certificates} & set(allowed)
