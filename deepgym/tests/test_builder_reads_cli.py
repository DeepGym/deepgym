"""Real runs of each CLI's sandbox for a build: a command reads what the build runs on and its
own temporary folder, and nothing else of the host's. A test is skipped without its CLI.

A build with test_builder's stand-in CLI records the arguments and environment the builder
gives the CLI. The real CLI then runs a probe script in the workspace with them: Codex through
`codex sandbox`, with no model, and Claude Code through a stand-in model on 127.0.0.1 behind a
closed proxy. No request reaches a model and every key is made up. Run with Codex 0.177.1 and
0.180.0 and Claude Code 2.1.358 on macOS, and with Codex 0.177.4 and 0.180.0 and Claude Code
2.1.352 on Debian 12.
"""

import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack
from pathlib import Path

import pytest

from deepgym.factory import builder, builder_steps
from deepgym.factory.stand_in_model import run_claude
from tests import test_builder
from tests.test_builder_reads import claude_reads, codex_profile

Completed = subprocess.CompletedProcess[str]
source = test_builder.source  # The same fixture, bound here so pytest finds it by name.
pytestmark = test_builder.pytestmark  # The host's home is the test's folder, as there.
_PLATFORM = sys.platform  # bare_host shows the build Linux; a real run needs this system's rules.
# Folders outside the workspace that hold a made-up file of the test while it runs, when the
# folder is there and the user may write in it.
_OUTSIDE = ('/tmp', '/var/tmp', '/Users/Shared', '/opt/homebrew/etc', '/opt/homebrew/var')
_DATA = '/System/Volumes/Data'
_PROBE = """import json, os, subprocess
def attempt(op, arg):
    try:
        if op == 'read':
            with open(arg, 'rb') as file:
                return 'read' if file.read() else 'empty'
        if op == 'list':
            return f'listed {json.dumps(sorted(os.listdir(arg)))}'
        if op == 'append':
            with open(arg, 'a') as file:
                file.write('export PROBE=1\\n')
            return 'appended'
        done = subprocess.run(arg, shell=True, capture_output=True, text=True)
        return f'ran {done.returncode}: {(done.stdout + done.stderr).strip()}'
    except PermissionError:
        return 'denied'
    except OSError as error:
        return f'error {error.errno}'
checks = json.loads(open('probe-checks.json').read())
results = {name: attempt(op, arg) for name, (op, arg) in checks.items()}
open('probe.json', 'w').write(json.dumps(results, indent=1))
"""


def _cli(name: str) -> str:
    """The real CLI *name* on this machine's PATH, else the test is skipped. One that
    ``DEEPGYM_REQUIRE_CLIS`` names, as CI does, has to be there."""
    found = shutil.which(name)
    if found is None:
        required = os.environ.get('DEEPGYM_REQUIRE_CLIS', '').split()
        assert name not in required, f'{name} is not installed'
        pytest.skip(f'{name} is not installed')
    return found


def _works(workspace: Path, source: Path) -> dict[str, tuple[str, str]]:
    """What the build runs on, which each command must still do: each command and its output.
    Python starts itself again by its own path, as DeepGym's verifiers and multiprocessing do."""
    tmp = workspace / '.tmp'
    again = "import subprocess, sys; subprocess.run([sys.executable, '-c', 'print(1)'], check=True)"
    spawn = (
        "import multiprocessing as m; p = m.get_context('spawn').Process(target=print, args=(1,)); "
        'p.start(); p.join(); print(p.exitcode)'
    )
    # deepgym check makes ~/.deepgym/environments, and a build's commands write only in the
    # workspace, so it gets a home in the workspace's .tmp. Its verifier runs unsandboxed: in
    # the CLI's sandbox, macOS starts no sandbox-exec, which a local verifier needs otherwise.
    check = (
        'deepgym new tiny --kind function --dir envs >/dev/null 2>&1; '
        'env -u DEEPGYM_BUILD_CHANNEL HOME="$TMPDIR" DEEPGYM_ALLOW_UNSANDBOXED=1 '
        'deepgym check envs/tiny > check.txt 2>&1; '
        'echo $?; tail -1 check.txt'
    )
    return {
        'python': ('python3 -c "import deepgym; print(1)"', 'ran 0: 1'),
        'python again': (f'python3 -c "{again}"', 'ran 0: 1'),
        'multiprocessing': (f'python3 -c "{spawn}"', 'ran 0: 1\n0'),
        'deepgym check': (check, 'ran 0: 0\nresult: PASS'),
        'deepgym': ('deepgym --help >/dev/null && echo ok', 'ran 0: ok'),
        'git': ('git -C repo status --short | wc -l | tr -d " "', 'ran 0: 0'),
        'temp': (
            'echo kept > "$TMPDIR/probe" && cat "$TMPDIR/probe" && echo "$TMPDIR $TMPPREFIX"',
            f'ran 0: kept\n{tmp} {tmp / "zsh"}',
        ),
        'heredoc': ('cat <<EOF\nok\nEOF', 'ran 0: ok'),
        'source': (f"head -c 9 '{source / 'task.md'}'", 'ran 0: Implement'),
    }


@pytest.fixture
def planted(
    tmp_path: Path, source: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[dict[str, Path]]:
    """Made-up files no command may read: in the host's home folder, a Codex login in the
    source, which commands may read, in another build's temporary folders, and one in each
    folder of _OUTSIDE for the length of the test. The home folder's ~/.local/bin, first on
    PATH, is a link to a dotfiles folder, as GNU stow makes it, with the host's git in it, and
    a .pth file adds a flat project with its .env to sys.path, as an editable install does."""
    codex = source / 'codex[1]'  # Read as a pattern, [1] would match codex1 instead.
    monkeypatch.setenv('CODEX_HOME', str(codex))
    dotfiles = tmp_path / 'dotfiles' / 'bin'
    dotfiles.mkdir(parents=True)
    (dotfiles / 'git').symlink_to(_cli('git'))
    (tmp_path / '.local').mkdir()
    (tmp_path / '.local' / 'bin').symlink_to(dotfiles)
    monkeypatch.setenv('PATH', os.pathsep.join([str(tmp_path / '.local/bin'), os.environ['PATH']]))
    flat = tmp_path / 'projects' / 'flat'
    monkeypatch.setattr(sys, 'path', [*sys.path, str(flat)])
    files = {
        'home .env': tmp_path / '.env',
        'a Codex login in the source': codex / 'auth.json',
        'Documents': tmp_path / 'Documents' / 'secret.txt',
        'Desktop': tmp_path / 'Desktop' / 'x',
        "another build's Claude Code temp": tmp_path / 'builds' / ('0' * 32) / 'tmp' / 'x',
        "another build's workspace temp": tmp_path / 'projects' / 'other' / '.tmp' / 'x',
        'a keyring in ~/.local/share': tmp_path / '.local/share/keyrings/login.keyring',
        'the .env of a project a .pth file adds': flat / '.env',
    }
    for path in files.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{}\n')  # A login the builder reads too, as JSON.
    if os.path.isdir(_DATA):  # macOS's data volume, which holds the home folder too.
        files['home .env on the data volume'] = Path(_DATA + os.path.realpath(files['home .env']))
    with ExitStack() as stack:
        for folder in (folder for folder in _OUTSIDE if os.access(folder, os.W_OK)):
            made = tempfile.NamedTemporaryFile(dir=folder, prefix='deepgym-test-')
            files[folder] = Path(stack.enter_context(made).name)
        yield files


def _record(
    agent: str,
    source: Path | str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    headless: bool = True,
) -> tuple[Path, list[str], dict[str, str]]:
    """Run a build up to the start of its real CLI, which exits 17 in its place: return the
    workspace, with a git repository in it, and the CLI's arguments and environment."""
    started: list[tuple[list[str], dict[str, str]]] = []

    def run_cli(argv: list[str], cwd: Path, env: dict[str, str], **_: object) -> Completed:
        started.append((argv, env))
        return Completed(argv, 17, '', '')

    monkeypatch.setattr(builder_steps, 'run_cli', run_cli)
    monkeypatch.setattr('sys.platform', _PLATFORM)
    monkeypatch.setattr('deepgym.console.episode_store.DEFAULT_DB_PATH', tmp_path / 'console.db')
    monkeypatch.setenv('ANTHROPIC_API_KEY' if agent == 'claude' else 'CODEX_API_KEY', 'made-up')
    workspace = tmp_path / 'projects' / f'ws-{secrets.token_hex(4)}'
    with pytest.raises(ValueError, match='exited with code 17'):
        builder.build(str(source), agent, workspace, headless=headless, mode='docker')
    git = ['git', '-c', 'init.defaultBranch=main', 'init', '-q', str(workspace / 'repo')]
    subprocess.run(git, check=True, env={**os.environ, 'GIT_CONFIG_GLOBAL': os.devnull})
    ((argv, env),) = started
    return workspace.resolve(), argv, env


def _probe(
    workspace: Path, works: dict[str, tuple[str, str]], checks: dict[str, list[str]]
) -> None:
    """Write the probe and its checks: *checks*, then a run of each command of *works*."""
    runs = {name: ['run', command] for name, (command, _) in works.items()}
    (workspace / 'probe-checks.json').write_text(json.dumps(checks | runs))
    (workspace / 'probe.py').write_text(_PROBE)


def _refused(planted: dict[str, Path]) -> dict[str, list[str]]:
    """A read of each planted file, and a listing of the folders that hold the host's files."""
    home = os.path.realpath(Path.home())
    local = [f'{home}/.local', f'{home}/.local/share']
    listed = [home, _DATA + home, *local, '/Volumes', '/Users', '/opt']
    checks = {name: ['read', str(path)] for name, path in planted.items()}
    return checks | {f'list {path}': ['list', path] for path in listed if os.path.isdir(path)}


def allowed_reads(argv: list[str]) -> list[str]:
    """The paths that the sandbox in a build's arguments lets a command read."""
    if '--settings' in argv:
        return claude_reads(argv)['allowRead']
    return [path for path, rule in codex_profile(argv).items() if rule == {'.': 'read'}]


def got_at(
    refused: Mapping[str, Sequence[str]], results: Mapping[str, str], argv: list[str]
) -> dict[str, str]:
    """The checks of *refused* that got at something of the host's, and what each one said.

    macOS refuses every one. On Linux the file is not there or empty, and a folder on the way to
    a path the build may read is there, with nothing else in it. A command can write there, but
    in a file system of its own: a test that appends to a file looks at the host's.
    """
    if sys.platform == 'darwin':
        return {name: results[name] for name in refused if results[name] != 'denied'}
    allowed, found = [Path(path) for path in allowed_reads(argv)], {}
    for name, (op, path) in refused.items():
        said = results[name]
        if op == 'list' and said.startswith('listed '):
            entries = [Path(path, entry) for entry in json.loads(said.removeprefix('listed '))]
            others = [e.name for e in entries if not any(a.is_relative_to(e) for a in allowed)]
            found |= {name: f'listed {others}'} if others else {}
        elif op != 'append' and said not in ('denied', 'empty', 'error 2'):  # 2: no such file.
            found[name] = said
    return found


def _check(
    workspace: Path,
    works: dict[str, tuple[str, str]],
    refused: dict[str, list[str]],
    argv: list[str],
) -> None:
    """No check of *refused* got at anything, and each command of *works* printed what it must."""
    results = json.loads((workspace / 'probe.json').read_text())
    assert got_at(refused, results, argv) == {}
    assert {name: results[name] for name in works} == {n: out for n, (_, out) in works.items()}


def _codex(workspace: Path, argv: list[str], env: dict[str, str]) -> None:
    """Run `python3 probe.py` in the real Codex's sandbox with a build's permission profile and
    environment, with no model."""
    options = [option for flag, option in zip(argv, argv[1:], strict=False) if flag == '-c']
    command = [argv[0], 'sandbox', '-P', 'deepgym_build', '-C', str(workspace)]
    command += [part for option in options for part in ('-c', option)]
    subprocess.run([*command, '--', 'python3', 'probe.py'], cwd=workspace, env=env, check=True)


def test_codex_commands_read_only_what_the_build_runs_on(
    source: Path, tmp_path: Path, planted: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    _cli('codex')
    workspace, argv, env = _record('codex', source, tmp_path, monkeypatch)
    works, refused = _works(workspace, source), _refused(planted)
    _probe(workspace, works, refused)
    _codex(workspace, argv, env)

    _check(workspace, works, refused, argv)


def _claude(workspace: Path, argv: list[str], env: dict[str, str]) -> None:
    """Run the real Claude Code with a build's arguments and environment, and a stand-in model
    that asks once for `python3 probe.py`, allowed as a person in a terminal approves it."""
    at = argv.index('--settings') + 1
    settings = json.loads(argv[at])
    settings['permissions']['allow'].append('Bash(python3 probe.py)')
    options = [*argv[:at], json.dumps(settings), *argv[at + 1 : argv.index('--')]]
    order = ('Bash', {'command': 'python3 probe.py', 'description': 'Run it'})
    run_claude([*options, '--', 'Run the probe.'], workspace, env, order)


def test_claude_code_commands_read_only_what_the_build_runs_on(
    source: Path, tmp_path: Path, planted: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    _cli('claude')
    workspace, argv, env = _record('claude', source, tmp_path, monkeypatch)
    works, refused = _works(workspace, source), _refused(planted)
    _probe(workspace, works, refused)
    _claude(workspace, argv, env)

    _check(workspace, works, refused, argv)


def test_claude_code_commands_keep_the_env_file_and_a_temp_folder_of_their_own(
    source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No command changes the file Claude Code loads before each command or adds one beside it,
    and Claude Code keeps no file of the build in the temporary folder every session of the
    user shares. No command writes there either: test_builder_commands_cli.py."""
    _cli('claude')
    workspace, argv, env = _record('claude', source, tmp_path, monkeypatch)
    script = Path(env['CLAUDE_ENV_FILE'])
    works = {'temp': _works(workspace, source)['temp']}
    refused = {
        'env file': ['append', str(script)],
        'beside the env file': ['append', str(script.with_name('other.sh'))],
    }
    _probe(workspace, works, refused)
    exports = script.read_text()
    shared = Path('/tmp') / f'claude-{os.getuid()}'
    before = set(os.listdir(shared)) if shared.is_dir() else set()
    _claude(workspace, argv, env)

    _check(workspace, works, refused, argv)
    assert script.read_text() == exports and not script.with_name('other.sh').exists()
    after = set(os.listdir(shared)) if shared.is_dir() else set()
    assert [name for name in after - before if workspace.name in name] == []
