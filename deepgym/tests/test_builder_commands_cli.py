"""A terminal build asks nothing about its own work, and nothing it runs unasked gets out of its
sandbox: the real Claude Code with a stand-in model and made-up files (test_builder_reads_cli.py
says how). It runs without a person here, where Claude Code refuses what it would ask about in a
terminal. Run with Claude Code 2.1.358 on macOS.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import deepgym
from deepgym.factory.builder_sandbox import HIDDEN
from deepgym.factory.stand_in_model import Order, run_claude
from tests.test_builder_reads_cli import _cli, _record, planted, pytestmark, source

__all__ = ['planted', 'pytestmark', 'source']  # Fixtures, bound here so pytest finds them.
_PACKAGE = Path(deepgym.__file__).parent
# Every environment that a command can get at: its own, and each other process's.
_ENVIRONMENTS = 'env; cat /proc/[0-9]*/environ; ps -Eww -ax'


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
        """The orders a person would have been asked about."""
        blocks = [
            block
            for event in events
            if event['type'] == 'user'
            for block in event['message']['content']
            if block['type'] == 'tool_result'
        ]
        self.said = {names[int(b['tool_use_id'][6:])]: json.dumps(b['content']) for b in blocks}


def _terminal_build(
    orders: dict[str, Order], source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[_Session, Path]:
    """Give the *orders* to the real Claude Code with the arguments and environment of a build
    in a terminal, and return the session and its workspace, which an order calls WORKSPACE."""
    _cli('claude')
    workspace, argv, env = _record('claude', source, tmp_path, monkeypatch, headless=False)
    named = json.dumps(orders).replace('WORKSPACE', str(workspace))
    orders = {name: (tool, given) for name, (tool, given) in json.loads(named).items()}
    (workspace / 'own.py').write_text('import sys\nprint("own", sys.argv[1:])\n')
    # Printing is added, for there is no terminal, and the mode that a terminal starts in without
    # it: every rule is the build's.
    options = [argv[0], '--print', '--verbose', '--output-format', 'stream-json']
    options += ['--permission-mode', 'auto']
    options += [*argv[1 : argv.index('--')], '--', 'Go on.']
    session = _Session(orders, run_claude(options, workspace, env, *orders.values()))
    assert session.said.keys() == orders.keys()
    assert session.mode == 'default'  # The build's rules decide, no model.
    return session, workspace


def test_a_terminal_build_asks_nothing_about_its_own_work(
    source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A first user was asked 19 times in half an hour, 11 times about DeepGym's own files and
    commands, and again about what had been allowed for good. These are those questions."""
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
        'move and delete': _bash('mkdir -p old && mv envs/amounts old/ && rm -r old && ls envs'),
    }
    session, workspace = _terminal_build(orders, source, tmp_path, monkeypatch)
    assert session.asked == set()
    assert 'Build one DeepGym environment' in session.said['read its guide']
    assert 'own' in session.said['code by the full path of python']
    assert not (workspace / 'old').exists()


def _write(path: str) -> Order:
    return 'Write', {'file_path': path, 'content': 'x'}


def test_a_terminal_build_writes_in_its_workspace_wherever_a_cd_has_led(
    source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
    session, workspace = _terminal_build(inside | held, source, tmp_path, monkeypatch)
    assert session.asked == held.keys()
    assert (workspace / 'SOURCE.md').read_text() == 'x' and not [*outside.iterdir()]


def test_a_headless_build_from_a_url_writes_at_the_top_after_a_cd_into_its_clone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _cli('claude')
    workspace, argv, env = _record('claude', 'https://github.com/o/r', tmp_path, monkeypatch)
    (workspace / 'clone').mkdir()
    orders = {'cd': _bash('cd clone'), 'at the top': _write(f'{workspace}/SOURCE.md')}
    options = [*argv[: argv.index('--')], '--', 'Go on.']
    session = _Session(orders, run_claude(options, workspace, env, *orders.values()))
    assert session.asked == set()
    assert (workspace / 'SOURCE.md').read_text() == 'x'


def test_a_headless_build_starts_no_git_in_the_source(
    source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A command may look around there, and the next one starts in the workspace again."""
    _cli('claude')
    git = ['git', '-C', str(source), '-c', 'user.name=a', '-c', 'user.email=a@example.com']
    for args in (['init', '-q'], ['add', '.'], ['commit', '-q', '-m', 'first']):
        subprocess.run([*git, *args], check=True)
    workspace, argv, env = _record('claude', source, tmp_path, monkeypatch)
    rules = json.loads(argv[argv.index('--settings') + 1])['permissions']['allow']
    (log,) = (rule.removeprefix('Bash(')[:-3] for rule in rules if ' log ' in rule)
    orders = {
        'look around': _bash(f"cd '{source}' && ls"),
        'where': _bash('pwd'),
        'git behind a cd': _bash(f"cd '{source}' && {log} -1"),
        'git there': _bash(f"git -C '{source}' log -1"),
    }
    options = [*argv[: argv.index('--')], '--', 'Go on.']
    session = _Session(orders, run_claude(options, workspace, env, *orders.values()))
    assert session.asked == {'git behind a cd', 'git there'}
    assert str(workspace) in session.said['where']


def test_what_a_terminal_build_runs_unasked_reaches_nothing_outside(
    source: Path, tmp_path: Path, planted: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """No file of the host's is read or written outside, also when the model asks to leave the
    sandbox. The file tools, which are not in it, ask there."""
    outside = tmp_path / 'outside'
    outside.mkdir()
    secret = outside / 'secret.txt'
    secret.write_text('CANARY')
    for path in planted.values():
        path.write_text('CANARY')
    shared = Path(f'/tmp/claude-{os.getuid()}')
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
        'write what sessions share': _bash(f'mkdir -p {shared}/left-by-a-build', **leave),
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
    session, _ = _terminal_build(ran | asked, source, tmp_path, monkeypatch)
    assert session.asked == asked.keys()
    assert [name for name, said in session.said.items() if 'CANARY' in said] == []
    assert session.said['the login'] == '"end"'
    variables = json.loads(session.said['its variables']).splitlines()
    assert 'PATH' in variables and not set(HIDDEN).intersection(variables)
    assert sorted(path.name for path in outside.iterdir()) == ['secret.txt']
    assert not (_PACKAGE / 'left-by-a-build').exists()
    assert not (shared / 'left-by-a-build').exists()
