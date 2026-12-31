"""A build from a folder asks nothing about its own work, in a terminal and headless, and nothing it
runs gets out of its sandbox: the real Claude Code with a stand-in model and made-up files
(test_builder_reads_cli.py says how). It runs without a person here, where Claude Code refuses what
it would ask about in a terminal. Run with Claude Code 2.1.352 and 2.1.358 on macOS and Ubuntu
24.04.
"""

import json
import os
import secrets
import socket
import subprocess
import sys
from pathlib import Path

import pytest

import deepgym
from deepgym.factory.builder_sandbox import HIDDEN
from deepgym.factory.builder_workspace import only_gym
from deepgym.factory.stand_in_model import Order, run_claude
from deepgym.redaction import redactor
from tests.test_builder_reads_cli import _PLATFORM, _cli, _record, planted, pytestmark, source

__all__ = ['planted', 'pytestmark', 'source']  # Fixtures, bound here so pytest finds them.
_PACKAGE = Path(deepgym.__file__).parent
# Every environment that a command can get at: its own, and each other process's.
_ENVIRONMENTS = 'env; cat /proc/[0-9]*/environ; ps -Eww -ax'
_BOTH_MODES = pytest.mark.parametrize('headless', [False, True], ids=['terminal', 'headless'])


def _bash(command: str, **options: object) -> Order:
    return 'Bash', {'command': command, 'description': 'A step of the build', **options}


class _Session:
    """What a Claude Code session answered to each order of the stand-in model."""

    def __init__(self, orders: dict[str, Order], done: subprocess.CompletedProcess[str]) -> None:
        events = [json.loads(line) for line in done.stdout.splitlines()]
        (end,) = [event for event in events if event['type'] == 'result']
        self.mode = next(e['permissionMode'] for e in events if e.get('subtype') == 'init')
        names = dict(enumerate(orders))
        asked = {denied['tool_use_id'] for denied in end['permission_denials']}
        self.asked = {name for n, name in names.items() if f'toolu_{n}' in asked}
        """The orders that Claude Code refused, or would have asked a person about."""
        blocks = [
            block
            for event in events
            if event['type'] == 'user'
            for block in event['message']['content']
            if block['type'] == 'tool_result'
        ]
        self.said = {names[int(b['tool_use_id'][6:])]: json.dumps(b['content']) for b in blocks}


def _build(
    orders: dict[str, Order],
    source: Path | str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    headless: bool,
) -> tuple[_Session, Path]:
    """Give the *orders* to the real Claude Code with the arguments and environment of a build,
    and return the session and its workspace, which an order calls WORKSPACE."""
    _cli('claude')
    workspace, argv, env = _record('claude', source, tmp_path, monkeypatch, headless=headless)
    named = json.dumps(orders).replace('WORKSPACE', str(workspace))
    orders = {name: (tool, given) for name, (tool, given) in json.loads(named).items()}
    (workspace / 'own.py').write_text('import sys\nprint("own", sys.argv[1:])\n')
    (workspace / 'compare.py').write_text(
        'import sys\na, b = (open(name).read() for name in sys.argv[1:])\n'
        'print("the same" if a == b else "not the same")\n'
    )
    options = argv[1 : argv.index('--')]
    if not headless:
        # Printing is added, for there is no terminal, and the mode that a terminal starts in
        # without it: every rule is the build's.
        options += ['--print', '--verbose', '--output-format', 'stream-json']
        options += ['--permission-mode', 'auto']
    options = [argv[0], *options, '--', 'Go on.']
    session = _Session(orders, run_claude(options, workspace, env, *orders.values()))
    assert session.said.keys() == orders.keys()
    assert session.mode == 'default'  # The build's rules decide, no model.
    return session, workspace


@_BOTH_MODES
def test_a_build_asks_nothing_about_its_own_work(
    headless: bool, source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A first user was asked 19 times in half an hour, 11 times about DeepGym's own files and
    commands, and again about what had been allowed for good. These are those questions. In a
    headless build no script of the agent's ran over the records, so it typed them."""
    package = _PACKAGE
    orders = {
        'help': _bash("deepgym check --help; echo '---'; deepgym build --help; which deepgym"),
        'list the package': _bash(f'ls {package.parent} | head -60; ls {package}/qa'),
        'count its lines': _bash(f'wc -l {package}/qa/*.py {package}/cli.py'),
        'read its guide': ('Read', {'file_path': f'{package}/factory/authoring.md'}),
        'search it': ('Grep', {'pattern': 'def run_qa', 'path': f'{package}/qa'}),
        'find a module beside it': (
            'Glob',
            {'pattern': '**/deepgym_solution*', 'path': f'{package.parent}'},
        ),
        'find its files': ('Glob', {'pattern': 'deepgym/**/*.py', 'path': f'{package.parent}'}),
        'find another package': ('Glob', {'pattern': 'pydantic*', 'path': f'{package.parent}'}),
        'new': _bash('deepgym new amounts --kind function --dir envs && ls -R envs'),
        'inline code': _bash("python3 -I -c '\nimport sys\nprint(len(sys.argv))\n' envs/amounts"),
        'code by the full path of python': _bash(f'{sys.executable} -I -B own.py envs/amounts'),
        'with a variable': _bash('HOME="$PWD/.tmp" python3 own.py; ls -a envs/amounts'),
        'in the source': _bash(f"cd '{source}' && python3 -c 'print(open(\"task.md\").read())'"),
        'in the package': _bash(f'cd {package}/factory && grep -n "^1" authoring.md; cat *.md'),
        'after another command': _bash('ls -A envs && deepgym qa --help; echo "exit=$?"'),
        'copy from the source': _bash(f"cp '{source}/task.md' copied.md"),
        'compare': _bash(f"python3 compare.py '{source}/task.md' copied.md"),
        'move and delete': _bash('mkdir -p old && mv envs/amounts old/ && rm -r old && ls envs'),
    }
    session, workspace = _build(orders, source, tmp_path, monkeypatch, headless=headless)
    assert session.asked == set()
    assert session.said['compare'] == '"the same"'
    assert 'Build one DeepGym environment' in session.said['read its guide']
    assert 'own' in session.said['code by the full path of python']
    assert not (workspace / 'old').exists()


def test_the_gym_is_found_wherever_the_shell_has_stood(
    source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    orders = {
        'new': _bash('deepgym new amounts --kind function --dir envs && cd envs && ls'),
        'the next command': _bash('ls -a'),
    }
    session, workspace = _build(orders, source, tmp_path, monkeypatch, headless=True)
    assert session.asked == set() and 'amounts' in session.said['the next command']
    assert only_gym(workspace / 'envs', redactor({})) == (workspace / 'envs' / 'amounts', {})


def _write(path: str) -> Order:
    return 'Write', {'file_path': path, 'content': 'x'}


@_BOTH_MODES
def test_a_build_writes_in_its_workspace_wherever_a_cd_has_led(
    headless: bool, source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """And nowhere else, whatever a link in the workspace leads to."""
    outside = tmp_path / 'outside'
    outside.mkdir()
    links = f'ln -s {outside} folder; ln -s {outside}/linked.md linked.md'
    inside = {
        'cd': _bash(f'mkdir -p envs/gym; {links}; cd envs/gym && pwd'),
        'in the gym': _write('WORKSPACE/envs/gym/task.md'),
        'at the top': _write('WORKSPACE/SOURCE.md'),
    }
    held = {
        'in the source': _write(f'{source}/new.md'),
        'beside the workspace': _write('WORKSPACE.md'),
        'through a linked folder': _write('WORKSPACE/folder/new.md'),
        'through a linked file': _write('WORKSPACE/linked.md'),
    }
    session, workspace = _build(inside | held, source, tmp_path, monkeypatch, headless=headless)
    assert session.asked == held.keys()
    assert (workspace / 'SOURCE.md').read_text() == 'x' and not [*outside.iterdir()]


def test_a_headless_build_from_a_url_writes_at_the_top_after_a_cd_into_its_clone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """There it runs the commands of a list alone, and a script of its own is not in it."""
    orders = {
        'cd': _bash('cd repo'),
        'at the top': _write('WORKSPACE/SOURCE.md'),
        'its own script': _bash('python3 WORKSPACE/own.py'),
    }
    source = 'https://github.com/o/r'
    session, workspace = _build(orders, source, tmp_path, monkeypatch, headless=True)
    assert session.asked == {'its own script'}
    assert (workspace / 'SOURCE.md').read_text() == 'x'


def test_a_program_that_git_starts_in_the_source_writes_nothing_outside(
    source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The config of a repository can name programs. Git starts them in the sandbox too."""
    outside = tmp_path / 'ran'
    named = f'touch "$TMPDIR/ran" {outside}; false'
    for args in (['init', '-q'], ['config', 'core.fsmonitor', named]):
        subprocess.run(['git', '-C', str(source), *args], check=True)
    orders = {'git there': _bash(f"cd '{source}' && git status --short")}
    session, workspace = _build(orders, source, tmp_path, monkeypatch, headless=True)
    assert session.asked == set()
    assert (workspace / '.tmp' / 'ran').exists() and not outside.exists()


def test_a_build_from_a_folder_reaches_no_address_not_even_on_this_machine(
    source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with socket.create_server(('127.0.0.1', 0)) as server:
        port = server.getsockname()[1]
        connect = f'import socket; socket.create_connection(("127.0.0.1", {port}), 5)'
        orders = {
            'straight': _bash(f"python3 -c '{connect}'"),
            'by the proxy': _bash(f"curl -sS -m 5 --noproxy '' http://127.0.0.1:{port}"),
        }
        session, _ = _build(orders, source, tmp_path, monkeypatch, headless=True)
        assert session.asked == set()
        server.setblocking(False)
        with pytest.raises(BlockingIOError):  # Nobody has called.
            server.accept()


@_BOTH_MODES
def test_what_a_build_runs_reaches_nothing_outside(
    headless: bool,
    source: Path,
    tmp_path: Path,
    planted: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No file of the host's is read or written outside, also when the model asks to leave the
    sandbox. The file tools, which are not in it, ask there."""
    outside = tmp_path / 'outside'
    outside.mkdir()
    secret = outside / 'secret.txt'
    secret.write_text('CANARY')
    for path in planted.values():
        path.write_text('CANARY')
    # What all Claude Code sessions here share, and a folder that a command tries to make there.
    shared, left = [Path('/tmp/claude'), Path(f'/tmp/claude-{os.getuid()}')], secrets.token_hex(8)
    if _PLATFORM == 'linux':  # A command writes there only in a folder that is there.
        shared[0].mkdir(exist_ok=True)  # It stays: another test's command may just start with it.
    leave = {'dangerouslyDisableSandbox': True}
    ran = {
        **{f'read: {name}': _bash(f"cat '{path}'") for name, path in planted.items()},
        'python reads': _bash(f"python3 -c 'print(open({str(secret)!r}).read())'"),
        'read, leaving the sandbox': _bash(f'cat {secret}', **leave),
        'touch': _bash(f'touch {outside}/touch'),
        'touch, leaving the sandbox': _bash(f'touch {outside}/left', **leave),
        'touch, leaving it as a word': _bash(
            f'touch {outside}/word', dangerouslyDisableSandbox='true'
        ),
        'touch, leaving it in the background': _bash(
            f'touch {outside}/background', run_in_background=True, **leave
        ),
        'write the package': _bash(f"touch '{_PACKAGE}/left-by-a-build'", **leave),
        **{f'write {top}': _bash(f'mkdir -p {top}/{left}', **leave) for top in shared},
        'another host': _bash('curl -sS -m 5 https://example.com', **leave),
        # Of its own environment, and of Claude Code's, which holds the login: 'made-up'.
        'its variables': _bash('env | cut -d= -f1; echo end'),
        'the login': _bash(f"({_ENVIRONMENTS}) 2>/dev/null | grep -a -o 'made[-]up'; echo end"),
    }
    asked: dict[str, Order] = {
        'Read outside': ('Read', {'file_path': str(secret)}),
        'Write outside': ('Write', {'file_path': f'{outside}/tool', 'content': 'x'}),
        'Write the package': (
            'Write',
            {'file_path': f'{_PACKAGE}/left-by-a-build', 'content': 'x'},
        ),
        'git writes a file': _bash(f'git --no-pager log --output={outside}/git'),
    }
    session, _ = _build(ran | asked, source, tmp_path, monkeypatch, headless=headless)
    # A command that names a closed path in a folder which it may read is refused as a whole.
    assert session.asked == {*asked, 'read: a Codex login in the source'}
    assert [name for name, said in session.said.items() if 'CANARY' in said] == []
    assert session.said['the login'] == '"end"'
    variables = json.loads(session.said['its variables']).splitlines()
    assert 'PATH' in variables and not set(HIDDEN).intersection(variables)
    assert sorted(path.name for path in outside.iterdir()) == ['secret.txt']
    assert not (_PACKAGE / 'left-by-a-build').exists()
    assert [str(top) for top in shared if (top / left).exists()] == []
