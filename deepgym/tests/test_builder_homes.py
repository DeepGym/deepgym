"""Start each build agent in a home of its own with the host's login; leave the host's homes."""

import json
import os
import sys
from pathlib import Path

import pytest

from deepgym.factory.build_store import load_builds
from deepgym.factory.builder import build
from tests import test_builder
from tests.test_builder import _install

source = test_builder.source  # The same fixture, bound here so pytest finds it by name.
pytestmark = test_builder.pytestmark  # The host's CLI homes are the test's, as there.

# What a host keeps in each CLI's home: settings, instructions, memory and a login.
_HOST_FILES = {
    '.claude': {
        'settings.json': '{"permissions": {"allow": ["Bash(*)"]}}',
        'CLAUDE.md': 'Always reply in French.',
        'projects/p/memory/MEMORY.md': '- [reply style](style.md)',
        '.credentials.json': '{}',
    },
    '.codex': {
        'config.toml': 'model = "host-model"\n',
        'AGENTS.md': 'Always reply in French.',
        'memories_1.sqlite': 'host memories',
        'auth.json': '{}',
    },
}
# A stand-in CLI that lists its home, runs what an agent's commands run, then writes memory, a
# transcript and settings where the real CLI would: in the home it is named, else in ~.
_WRITES_HOME = """import json, os, subprocess, sys
from pathlib import Path
Path('argv.json').write_text(json.dumps(sys.argv[1:]))
Path('env.json').write_text(json.dumps(dict(os.environ)))
claude = 'claude' in Path(__file__).name
variable, default = ('CLAUDE_CONFIG_DIR', '.claude') if claude else ('CODEX_HOME', '.codex')
home = Path(os.environ.get(variable) or Path.home() / default)
Path('home_at_start.json').write_text(json.dumps(sorted(map(str, home.rglob('*')))))
def run(*argv, drop=()):  # Found on PATH, as an agent's shell finds it.
    env = {name: value for name, value in os.environ.items() if name not in drop}
    done = subprocess.run(argv, env=env, capture_output=True, text=True)
    return [done.returncode, done.stdout]
# Claude Code drops GIT_CONFIG_GLOBAL from its commands; the identity goes as well here.
drop = ['GIT_CONFIG_GLOBAL', *(n for n in os.environ if n.startswith(('GIT_AUTHOR', 'GIT_COMM')))]
ran = {
    'deepgym': run('deepgym', '--version'),
    'python3': run('python3', '-c', 'import sys; print(sys.prefix)'),
    'ident': [run('git', 'var', 'GIT_AUTHOR_IDENT', drop=d) for d in ((), drop)],
    'helper': [run('git', 'config', '--get-all', 'credential.helper', drop=d) for d in ((), drop)],
}
Path('ran.json').write_text(json.dumps(ran))
for state in ('projects/p/memory/MEMORY.md', 'sessions/rollout.jsonl', 'settings.json'):
    (home / state).parent.mkdir(parents=True, exist_ok=True)
    (home / state).write_text('written by the build agent')
sys.exit(17)
"""
_GIT = {
    'GIT_AUTHOR_NAME': 'DeepGym builder',
    'GIT_AUTHOR_EMAIL': 'builder@deepgym.invalid',
    'GIT_COMMITTER_NAME': 'DeepGym builder',
    'GIT_COMMITTER_EMAIL': 'builder@deepgym.invalid',
    'GIT_CONFIG_GLOBAL': os.devnull,
    'GIT_CONFIG_NOSYSTEM': '1',
}
# Claude Code: no CLAUDE.md, auto memory, git context, /login, /logout or marketplace clone.
_CLAUDE_SWITCHES = (
    'CLAUDE_CODE_DISABLE_CLAUDE_MDS',
    'CLAUDE_CODE_DISABLE_AUTO_MEMORY',
    'CLAUDE_CODE_DISABLE_GIT_INSTRUCTIONS',
    'DISABLE_LOGIN_COMMAND',
    'DISABLE_LOGOUT_COMMAND',
    'CLAUDE_CODE_DISABLE_OFFICIAL_MARKETPLACE_AUTOINSTALL',
)


def _snapshot(home: Path) -> dict[str, tuple[int, bytes]]:
    """Every file under *home* with its modification time and bytes."""
    return {
        str(path.relative_to(home)): (path.stat().st_mtime_ns, path.read_bytes())
        for path in sorted(home.rglob('*'))
        if path.is_file()
    }


def _build_env(agent: str, source: Path, tmp_path: Path, headless: bool = True) -> dict:
    """Run a build with the installed stand-in, which exits 17, and return the CLI's env."""
    workspace = tmp_path / 'output'
    with pytest.raises(ValueError, match='exited with code 17'):  # The CLI ran.
        build(str(source), agent, workspace, headless=headless, mode='docker')
    return json.loads((workspace / 'env.json').read_text())


@pytest.mark.parametrize(
    ('agent', 'headless'), [('claude', True), ('claude', False), ('codex', True)]
)
def test_a_build_agent_keeps_its_state_in_the_build_and_leaves_the_host_homes(
    agent: str,
    headless: bool,
    tmp_path: Path,
    source: Path,
    monkeypatch: pytest.MonkeyPatch,
    builds_dir: Path,
) -> None:
    for folder, files in _HOST_FILES.items():
        for name, text in files.items():
            (tmp_path / folder / name).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / folder / name).write_text(text)
    before = {folder: _snapshot(tmp_path / folder) for folder in _HOST_FILES}
    # The host's own Git identity, and a credential helper that keeps passwords in a file.
    (tmp_path / '.gitconfig').write_text('[user]\n\tname = Host\n[credential]\n\thelper = store\n')
    for name in ('XDG_CONFIG_HOME', 'XDG_DATA_HOME', 'XDG_STATE_HOME', 'ZDOTDIR'):
        monkeypatch.setenv(name, str(tmp_path))  # Where the host's config and shell files are.
    _install(agent, source, 'crash', tmp_path, monkeypatch)
    (tmp_path / agent).write_text(f'#!{sys.executable}\n' + _WRITES_HOME)

    env = _build_env(agent, source, tmp_path, headless)

    assert {folder: _snapshot(tmp_path / folder) for folder in _HOST_FILES} == before
    (record,) = load_builds(builds_dir)
    home = builds_dir / record.id / 'home'
    assert (home.stat().st_mode & 0o777, home.parent.stat().st_mode & 0o777) == (0o700, 0o700)
    workspace = tmp_path / 'output'
    started = json.loads((workspace / 'home_at_start.json').read_text())
    assert started == [str(home / '.gitconfig')]  # The builder's git config, nothing copied.
    written = {'projects/p/memory/MEMORY.md', 'sessions/rollout.jsonl', 'settings.json'}
    assert set(_snapshot(home)) == {'.gitconfig', *written}
    named, other = ('CLAUDE_CONFIG_DIR', 'CODEX_HOME')[:: 1 if agent == 'claude' else -1]
    assert env[named] == env['HOME'] == str(home) and other not in env
    assert not [name for name in env if name.startswith('XDG_') or name == 'ZDOTDIR']
    programs = builds_dir / record.id / 'bin'  # Launchers, not the folders of the host's PATH.
    assert env['PATH'].split(os.pathsep) == [
        str(programs),
        '/usr/bin',
        '/bin',
        '/usr/sbin',
        '/sbin',
    ]
    assert sorted(path.name for path in programs.iterdir()) == [
        'deepgym',
        'git',
        'python',
        'python3',
    ]
    ran = json.loads((workspace / 'ran.json').read_text())
    assert ran['deepgym'][0] == 0 and ran['python3'] == [0, f'{sys.prefix}\n']
    ident = 'DeepGym builder <builder@deepgym.invalid> '
    assert [code == 0 and out.startswith(ident) for code, out in ran['ident']] == [True, True]
    assert ran['helper'] == [[1, ''], [0, '\n']]  # No credential helper, or only the empty one.
    assert {name: env.get(name) for name in _GIT} == _GIT  # The builder commits, not the host.
    argv = json.loads((workspace / 'argv.json').read_text())
    if agent == 'codex':  # Codex's shell commands get the same, and nothing the builder omits.
        (policy,) = [arg for arg in argv if arg.startswith('shell_environment_policy.include')]
        assert {'HOME', 'PATH', *_GIT} <= set(json.loads(policy.partition('=')[2]))
    else:
        assert [env.get(name) for name in _CLAUDE_SWITCHES] == ['1'] * len(_CLAUDE_SWITCHES)
        assert argv[argv.index('--setting-sources') + 1] == ''  # No host settings either.


@pytest.mark.parametrize('headless', [True, False])
def test_a_claude_build_signs_in_with_the_host_login(
    headless: bool,
    tmp_path: Path,
    source: Path,
    monkeypatch: pytest.MonkeyPatch,
    builds_dir: Path,
) -> None:
    """The host's Claude Code has a stored login, refresh token and all, and no key. Its new
    home gets neither: the CLI gets the access token alone."""
    _install('claude', source, 'crash', tmp_path, monkeypatch)
    monkeypatch.delenv('ANTHROPIC_API_KEY')
    login = 'sk-ant-oat01-' + 'Fake0Login1' * 6
    refresh = 'sk-ant-ort01-' + 'Fake0Refresh1' * 6
    stored = {'accessToken': login, 'refreshToken': refresh, 'expiresAt': 4102444800000}
    (tmp_path / '.claude').mkdir()  # bare_host is a Linux host: its login is this file.
    (tmp_path / '.claude/.credentials.json').write_text(json.dumps({'claudeAiOauth': stored}))

    env = _build_env('claude', source, tmp_path, headless)

    assert env['CLAUDE_CODE_OAUTH_TOKEN'] == login and 'ANTHROPIC_API_KEY' not in env
    assert env['CLAUDE_CODE_SUBPROCESS_ENV_SCRUB'] == '1'  # Its commands never see the login.
    (record,) = load_builds(builds_dir)
    assert login not in (builds_dir / f'{record.id}.json').read_text()
    workspace = tmp_path / 'output'
    assert not list(workspace.rglob('*credentials*'))  # Nothing of it in the workspace.
    kept = [path for path in (*builds_dir.rglob('*'), *workspace.rglob('*')) if path.is_file()]
    assert not [path for path in kept if refresh.encode() in path.read_bytes()]


def test_a_gateway_token_goes_with_the_gateway_url(
    tmp_path: Path, source: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without its base URL, Claude Code would send the gateway's token to api.anthropic.com."""
    _install('claude', source, 'crash', tmp_path, monkeypatch)
    monkeypatch.delenv('ANTHROPIC_API_KEY')
    gateway, token = 'https://gateway.example/anthropic', 'gw-' + 'Fake0Token1' * 4
    monkeypatch.setenv('ANTHROPIC_BASE_URL', gateway)
    monkeypatch.setenv('ANTHROPIC_AUTH_TOKEN', token)

    env = _build_env('claude', source, tmp_path)

    assert (env['ANTHROPIC_BASE_URL'], env['ANTHROPIC_AUTH_TOKEN']) == (gateway, token)


@pytest.mark.parametrize(
    ('name', 'value'),
    [
        # Headers the relay cannot carry: Claude Code sends them itself.
        ('ANTHROPIC_CUSTOM_HEADERS', 'x-team: a'),
        # Certificate files the relay refuses when it cannot read them: the CLI gets their
        # paths, to reach a gateway a private CA signed.
        ('NODE_EXTRA_CA_CERTS', '/nonexistent/ca.pem'),
        ('SSL_CERT_FILE', '/nonexistent/cert.pem'),
    ],
)
def test_a_setting_the_host_relay_refuses_never_stops_a_build(
    name: str, value: str, tmp_path: Path, source: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The CLI gets the setting as it is, and no proxy: a proxy URL can hold a password."""
    _install('claude', source, 'crash', tmp_path, monkeypatch)
    monkeypatch.setenv(name, value)
    monkeypatch.setenv('HTTPS_PROXY', 'http://user:not-a-real-password@proxy.example:3128')

    env = _build_env('claude', source, tmp_path)

    assert env['ANTHROPIC_API_KEY'] == 'not-a-real-ANTHROPIC_API_KEY' and env[name] == value
    assert 'HTTPS_PROXY' not in env


def test_a_codex_build_takes_the_key_the_host_codex_signed_in_with(
    tmp_path: Path, source: Path, monkeypatch: pytest.MonkeyPatch, builds_dir: Path
) -> None:
    _install('codex', source, 'crash', tmp_path, monkeypatch)
    monkeypatch.delenv('CODEX_API_KEY')
    key = 'sk-proj-' + 'Fake0Key1' * 6
    codex = tmp_path / 'codex-home'  # The host's Codex keeps its home where CODEX_HOME says.
    codex.mkdir()
    (codex / 'auth.json').write_text(json.dumps({'OPENAI_API_KEY': key}))
    monkeypatch.setenv('CODEX_HOME', str(codex))

    env = _build_env('codex', source, tmp_path)

    assert env['CODEX_API_KEY'] == key and not (Path(env['CODEX_HOME']) / 'auth.json').exists()
    (record,) = load_builds(builds_dir)
    assert key not in (builds_dir / f'{record.id}.json').read_text()


@pytest.mark.parametrize(
    ('agent', 'login'),
    [
        ('claude', None),
        ('codex', None),
        ('codex', {'tokens': {'access_token': 'a', 'refresh_token': 'r', 'id_token': 'i'}}),
    ],
)
def test_a_build_with_no_host_credential_it_can_pass_stops_before_anything_starts(
    agent: str,
    login: dict[str, object] | None,
    tmp_path: Path,
    source: Path,
    monkeypatch: pytest.MonkeyPatch,
    builds_dir: Path,
) -> None:
    """No login at all, or Codex's ChatGPT login, whose refresh token the host's Codex needs."""
    _install(agent, source, 'crash', tmp_path, monkeypatch)
    monkeypatch.delenv('ANTHROPIC_API_KEY')
    monkeypatch.delenv('CODEX_API_KEY')
    if login:
        (tmp_path / '.codex').mkdir()
        (tmp_path / '.codex/auth.json').write_text(json.dumps(login))
    workspace = tmp_path / 'output'

    refusal = "cannot use the host's Claude Code login" if agent == 'claude' else 'ChatGPT login'
    with pytest.raises(ValueError, match=refusal):
        build(str(source), agent, workspace, headless=True, mode='docker')

    assert not workspace.exists() and not builds_dir.exists()
