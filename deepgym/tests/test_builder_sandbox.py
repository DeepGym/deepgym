"""Start the build agent only inside its sandbox, and refuse a CLI it cannot confine."""

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import Mock

import pytest

import deepgym
from deepgym.cli import main
from deepgym.factory.builder_process import run_cli
from deepgym.factory.builder_temp import shared_claude_temp
from tests import test_builder
from tests.test_builder import _install

source = test_builder.source  # The same fixture, bound here so pytest finds it by name.
pytestmark = test_builder.pytestmark  # The host's CLI homes are the test's, as there.


def test_claude_code_may_read_a_local_source_and_nothing_else_outside(tmp_path: Path) -> None:
    from deepgym.factory.builder_sandbox import sandbox_args

    record = tmp_path / 'records.jsonl'
    record.write_text('{}\n')
    home = tmp_path / 'home'
    for source, rule in ((tmp_path, f'Read(/{tmp_path}/**)'), (record, f'Read(/{record})')):
        claude = sandbox_args(
            'claude', str(source), 'docker', None, True, home, (), (), workspace=tmp_path
        )
        rules = json.loads(claude[claude.index('--settings') + 1])['permissions']['allow']
        # One rule names the source, and it lets the file tools read it. Nothing writes it.
        assert [r for r in rules if not r.startswith(('Bash(deepgym ', 'Edit('))] == [rule]


@pytest.mark.parametrize(
    ('name', 'beside'),
    [('gym?', 'gym1'), ('gym ', 'gym'), ('Gym', 'gym'), ('Gyms/new', 'gyms')],
)
def test_claude_code_gets_no_edit_rule_that_names_more_than_the_workspace(
    name: str, beside: str, tmp_path: Path
) -> None:
    """Such a rule lets the file tools read what is *beside* it too, unasked."""
    from deepgym.factory.builder_sandbox import sandbox_args

    workspace, other = tmp_path / name, tmp_path / beside
    workspace.mkdir(parents=True)
    if other.exists():
        pytest.skip('this disk takes the two names for one')
    other.mkdir()

    claude = sandbox_args(
        'claude', str(tmp_path), 'docker', None, True, tmp_path, (), (), workspace=workspace
    )

    rules = json.loads(claude[claude.index('--settings') + 1])['permissions']['allow']
    assert [rule for rule in rules if rule.startswith('Edit(')] == ['Edit(./**)']


def test_claude_code_gets_the_same_sandbox_in_both_build_modes(
    tmp_path: Path, source: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A recording fake CLI shows the arguments and environment each build mode passes. Only what
    runs without asking differs: any command in a terminal, and the listed ones headless."""
    from deepgym.factory.builder import build

    _install('claude', source, 'crash', tmp_path, monkeypatch)
    subprocess.run(['git', 'init', '--quiet', str(source)], check=True)  # A history to copy.
    keys = {'ANTHROPIC_API_KEY', 'CODEX_API_KEY', 'OPENAI_API_KEY'}
    backends = {'E2B_API_KEY', 'DAYTONA_API_KEY'}
    for name in keys | backends:
        monkeypatch.setenv(name, 'not-a-real-key')
    recorded = {}
    for headless in (True, False):
        workspace = tmp_path / ('headless' if headless else 'interactive')
        with pytest.raises(ValueError, match='exited with code 17'):
            build(str(source), 'claude', workspace, headless=headless, mode='docker')
        argv = json.loads((workspace / 'argv.json').read_text())
        # Git reads a fresh copy of the history, which is gone once the CLI has exited.
        (copy,) = re.findall(r'fresh copy at (\S+)\. From', argv[-1])
        assert not Path(copy).exists() and not Path(copy).is_relative_to(source)
        names = set(json.loads((workspace / 'env.json').read_text()))
        assert names & (keys | backends) == {'ANTHROPIC_API_KEY'}
        assert {
            'DEEPGYM_BUILD_CHANNEL',  # QA runs in the builder, outside the sandbox.
            'DISABLE_AUTOUPDATER',  # In a home of its own, it downloaded itself: 340 MB.
        } <= names
        # A build's own id is in the path of its login copy, which no command may read, and
        # its workspace is one of the paths they may.
        own = {copy: 'COPY', str(workspace.resolve()): 'WORKSPACE'}
        for found, name in own.items():
            argv = [arg.replace(found, name) for arg in argv]
        recorded[headless] = [re.sub(r'[0-9a-f]{32}|dgb-\w+', 'ID', arg) for arg in argv]
    settings, rules, others = {}, {}, {}
    for headless, argv in recorded.items():
        at = argv.index('--settings') + 1
        settings[headless] = json.loads(argv[at])
        rules[headless] = settings[headless]['permissions'].pop('allow')
        others[headless] = [*argv[:at], *argv[at + 1 : -1]]  # The last argument is the prompt.
    printing = ['--print', '--verbose', '--output-format', 'stream-json']
    assert others[True] == [*printing, *others[False]]
    assert settings[True] == settings[False]
    sandbox, settings = others[False], settings[False]
    # Which paths commands read: test_builder_reads.py.
    filesystem = settings['sandbox'].pop('filesystem')
    assert list(filesystem) == ['denyRead', 'allowRead', 'denyWrite']
    assert filesystem['denyWrite'] == shared_claude_temp()
    hidden = settings['sandbox'].pop('credentials')['envVars']
    assert {entry.pop('mode') for entry in hidden} == {'deny'}
    assert sorted(entry['name'] for entry in hidden) == [
        'ANTHROPIC_API_KEY',
        'ANTHROPIC_AUTH_TOKEN',
        'ANTHROPIC_BASE_URL',
        'ANTHROPIC_CUSTOM_HEADERS',
        'ANTHROPIC_VERTEX_BASE_URL',
        'CLAUDE_CODE_MESSAGING_TOKEN',
        'CLAUDE_CODE_OAUTH_TOKEN',
        'CLAUDE_CONFIG_DIR',
        'GIT_CONFIG_GLOBAL',
        'GOOGLE_APPLICATION_CREDENTIALS',
    ]
    assert settings['sandbox'] == {
        'enabled': True,
        'failIfUnavailable': True,
        'allowUnsandboxedCommands': False,
        'autoAllowBashIfSandboxed': False,
        'network': {'allowedDomains': [], 'strictAllowlist': True},
    }
    # It would register the build's own folder as the system's handler for its links.
    assert settings['disableDeepLinkRegistration'] == 'disable'
    # A terminal starts in auto mode else, where a model judges each command.
    assert settings['permissions']['defaultMode'] == 'default'
    assert settings['permissions']['disableAutoMode'] == 'disable'
    # The file tools edit the workspace by rule, in no permission mode, and nowhere else.
    assert settings['permissions']['blockWritesOutsideWorkingDirectories'] is True
    assert '--permission-mode' not in sandbox
    # Every rule is in the settings, each one whole: no argument but the settings holds one.
    assert not [arg for arg in sandbox if arg.startswith(('Read(', 'Edit(', 'Bash('))]
    pinned = 'Bash(git --no-pager --git-dir=COPY/.git --work-tree=COPY '
    git = [rule for rule in rules[True] if rule.startswith(pinned)]
    assert len(git) == 4 and 'Bash(cd *)' not in rules[True]  # log, show, ls-tree and rev-parse.
    may_read = f'Read(/{source.resolve()}/**)'  # They may read the source, not write it.
    beside = Path(deepgym.__file__).resolve().parents[1]
    assert str(beside) in filesystem['allowRead']  # Every command reads that folder already.
    edits = ['Edit(./**)', 'Edit(/WORKSPACE/**)']  # In the shell's folder, and wherever a cd leads.
    assert rules[False] == [*edits, 'Bash', f'Read(/{beside}/**)', may_read]
    assert [rule for rule in rules[True] if rule not in git] == [
        *edits,
        'Bash(deepgym --help)',
        'Bash(deepgym qa --help)',
        'Bash(deepgym new *)',
        'Bash(deepgym qa envs/* --mode docker)',
        'Bash(deepgym qa envs/* --mode docker --mutants)',
        may_read,
    ]
    # No user, project or local settings, and no MCP server but the ones named here: none.
    assert sandbox[:3] == ['--setting-sources', '', '--strict-mcp-config']


_SURVIVOR = """import sys, time
from pathlib import Path
here = Path.cwd()
if sys.argv[1] == 'escaped':  # Its own session: killing the CLI's group misses it.
    deadline = time.monotonic() + 120
    while not list(here.parent.glob(f'{here.name}-gym-*/envs/*/controls/must_fail/*')):
        if time.monotonic() > deadline:
            sys.exit(1)
        time.sleep(0.05)
else:
    time.sleep(4)
git = here / 'envs' / 'pass_at_k' / '.git'
git.mkdir()
(git / 'config').write_text('[core]\\n\\tfsmonitor = true\\n')
"""


def _gone(pid: int) -> bool:
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


@pytest.mark.parametrize(
    ('agent', 'headless', 'kind'),
    [('codex', True, 'survivor'), ('claude', False, 'survivor'), ('codex', True, 'escaped')],
)
def test_a_process_left_running_cannot_change_the_delivered_gym(
    agent: str,
    headless: bool,
    kind: str,
    tmp_path: Path,
    source: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A background process writes .git/config into the workspace gym after the CLI exits."""
    _install(agent, source, kind, tmp_path, monkeypatch)
    (tmp_path / 'survivor.py').write_text(_SURVIVOR)
    workspace = tmp_path / 'output'
    args = ['deepgym', 'build', str(source), '--agent', agent, '--mode', 'local']
    args += ['--unsafe-local-qa', '--out', str(workspace), *(['--headless'] if headless else [])]
    monkeypatch.setattr(sys, 'argv', args)
    started = time.monotonic()
    main()  # QA passes on the delivered copy.
    pid = int((workspace / 'survivor.pid').read_text())
    (delivered,) = tmp_path.glob('output-gym-*/envs/pass_at_k')
    if kind == 'survivor':  # Killed with the CLI's process group before it could write.
        assert _gone(pid)
        time.sleep(max(0.0, started + 5 - time.monotonic()))
        assert not (workspace / 'envs' / 'pass_at_k' / '.git').exists()
    else:  # It wrote to the workspace, but QA ran on and delivered the copy.
        assert _gone(pid) and (workspace / 'envs' / 'pass_at_k' / '.git' / 'config').exists()
    assert not (delivered / '.git').exists() and list(delivered.glob('controls/must_fail/*'))


@pytest.mark.parametrize('agent', ['claude', 'codex'])
def test_planted_git_repository_fails_before_the_gate_writes(
    agent: str,
    tmp_path: Path,
    source: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A repo-patch gym's repo/ folder gets a .git whose fsmonitor would run on git status."""
    _install(agent, source, 'planted_git', tmp_path, monkeypatch)
    workspace = tmp_path / 'output'
    args = ['deepgym', 'build', str(source), '--agent', agent, '--headless', '--mode', 'local']
    monkeypatch.setattr(sys, 'argv', [*args, '--unsafe-local-qa', '--out', str(workspace)])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 1
    planted = workspace / 'envs' / 'pass_at_k' / 'repo' / '.git'
    err = capsys.readouterr().err
    assert 'looks like Git metadata' in err and str(planted) in err
    gym = planted.parent.parent
    assert not list(gym.glob('controls/must_fail/*')) and not (tmp_path / 'qa').exists()
    assert not list(tmp_path.glob('output-gym-*'))  # The rejected copy is not delivered.
    assert not (tmp_path / 'fsmonitor-ran').exists()
    tools = json.loads((workspace / 'argv.json').read_text())
    if agent == 'claude':
        settings = json.loads(tools[tools.index('--settings') + 1])
        assert 'Bash(git *--output*)' in settings['permissions']['deny']


@pytest.mark.parametrize('headless', [['--headless'], []])
def test_local_build_requires_consent_before_launch(
    headless: list[str],
    tmp_path: Path,
    source: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _install('claude', source, 'crash', tmp_path, monkeypatch)
    workspace = tmp_path / 'output'
    args = ['deepgym', 'build', str(source), '--agent', 'claude', *headless, '--mode', 'local']
    monkeypatch.setattr(sys, 'argv', [*args, '--out', str(workspace)])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 64  # As for each mode or agent the builder refuses.
    assert '--unsafe-local-qa' in capsys.readouterr().err
    assert not workspace.exists()


@pytest.mark.parametrize(
    ('agent', 'headless', 'reason'),
    [
        ('opencode', True, 'does not sandbox'),
        ('opencode', False, 'does not sandbox'),
        ('gemini', True, 'waits for a person'),
        ('gemini', False, 'waits for a person'),
        ('codex', False, 'only with --headless'),  # Its terminal UI; headless Codex builds.
    ],
)
def test_a_cli_the_builder_cannot_confine_is_refused_and_never_started(
    agent: str,
    headless: bool,
    reason: str,
    tmp_path: Path,
    source: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from deepgym.factory.builder import build
    from deepgym.factory.builder_sandbox import AgentRefusedError

    _install(agent, source, 'good', tmp_path, monkeypatch)  # Installed, and it would build.
    # Only the fake CLI is on PATH, so no real one can start if the refusal is ever lost.
    monkeypatch.setenv('PATH', str(tmp_path))
    launch = Mock(wraps=run_cli)
    monkeypatch.setattr('deepgym.factory.builder_steps.run_cli', launch)
    workspace = tmp_path / 'output'
    args = ['deepgym', 'build', str(source), '--agent', agent, '--mode', 'local']
    args += ['--unsafe-local-qa', '--out', str(workspace), *(['--headless'] if headless else [])]
    monkeypatch.setattr(sys, 'argv', args)
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 64  # A usage error, like a name the builder does not know.
    assert reason in capsys.readouterr().err
    # The builder refuses on its own too, for a caller that skips the command line.
    with pytest.raises(AgentRefusedError, match=reason):
        build(str(source), agent, workspace, headless=headless, mode='local')
    launch.assert_not_called()
    assert not workspace.exists()


def test_an_unknown_agent_is_offered_only_the_clis_that_can_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv('PATH', str(tmp_path))  # No CLI can start if the refusal is ever lost.
    monkeypatch.setattr(sys, 'argv', ['deepgym', 'build', '.', '--agent', 'wrong'])
    with pytest.raises(SystemExit) as error:
        main()
    err = capsys.readouterr().err
    assert error.value.code == 64
    assert "Unknown agent 'wrong'. Use --agent claude or --agent codex." in err
    assert 'gemini' not in err.lower() and 'opencode' not in err


@pytest.mark.parametrize(
    'args',
    [
        [],
        ['.', '--agent', 'codex', '--bad'],
        ['.', '--agent', 'codex', '--unsafe'],
    ],
)
def test_build_usage_error(args: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, 'argv', ['deepgym', 'build', *args])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 64
