"""What a build says before the session when the CLI on a person's PATH does not start as a build
starts it: which one that is, what it said, and a way that works."""

import os
import sys
from pathlib import Path

import pytest

from deepgym.cli import main
from deepgym.factory import builder_start
from deepgym.factory.builder_start import NotReadyError, check_cli
from tests import test_builder
from tests.test_builder_installs import _file

pytestmark = test_builder.pytestmark  # The host's CLI homes are the test's, as there.

# What a person reads: each CLI by its name, and the command that installs one that starts.
_LABELS = {
    'claude': (
        'Claude Code',
        'npm install -g @anthropic-ai/claude-code --allow-scripts=@anthropic-ai/claude-code',
    ),
    'codex': ('Codex', 'npm install -g @openai/codex'),
}


def _stand_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str, name: str = 'codex'
) -> str:
    """A CLI that is a shell script, taken for a program."""
    monkeypatch.setattr(builder_start, 'is_script_in_front', lambda cli: False)
    return str(_file(tmp_path / 'cli' / name, f'#!/bin/sh\n{text}\n'))


def test_a_cli_is_tried_as_a_build_starts_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, builds_dir: Path
) -> None:
    """With a build's environment and, for Codex, one command in the sandbox of its agent's
    commands. Nothing stays behind."""
    log = tmp_path / 'log'
    banner = '1.2.3 (codex and Claude)'
    note = f'echo "$PWD|$HOME|$PATH|$MINE|$*" >> {log}; echo note >&2; echo "{banner}"'
    cli = _stand_in(tmp_path, monkeypatch, note)
    monkeypatch.setenv('MINE', 'secret')

    assert check_cli('claude', cli, '/source') == banner
    assert check_cli('codex', cli, '/source') == banner

    calls = [line.split('|') for line in log.read_text().splitlines()]
    assert [call[-1].split()[0] for call in calls] == ['--version', '--version', 'sandbox']
    assert calls[2][-1].startswith('sandbox -P deepgym_build -C ')
    assert calls[2][-1].endswith(' -- deepgym --version')
    for folder, home, path, mine, _ in calls:
        trial = Path(home).parent
        assert trial.parent == builds_dir.resolve() and Path(folder) == trial / 'workspace'
        assert path == f'{trial}/bin:/usr/bin:/bin:/usr/sbin:/sbin' and mine == ''
    assert list(builds_dir.iterdir()) == []


@pytest.mark.parametrize('agent', ['claude', 'codex'])
def test_a_cli_that_does_not_start_is_said_before_the_session(
    agent: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli = _stand_in(
        tmp_path, monkeypatch, 'echo "env: node: No such file or directory" >&2; exit 127'
    )
    label, install = _LABELS[agent]
    with pytest.raises(NotReadyError) as stopped:
        check_cli(agent, cli, '/source')
    assert str(stopped.value) == (
        f'{label} does not start. DeepGym gives it a PATH and a home of its own, so it may still '
        'start in your terminal. It says: env: node: No such file or directory. This one is '
        f'{cli}. Install another with {install}, and put it first on your PATH.'
    )


@pytest.mark.parametrize('release', ['0.156.1', '0.157.0', '1.0.0'])
def test_a_codex_too_old_for_an_address_is_said_with_the_release_it_needs(
    release: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A source on this machine needs no network, so any Codex that starts will do."""
    banner = f'codex-cli {release}'
    cli = _stand_in(tmp_path, monkeypatch, f'echo "{banner}"')
    assert check_cli('codex', cli, '/source') == banner
    address = 'https://github.com/un33k/python-slugify'
    if release != '0.156.1':
        assert check_cli('codex', cli, address) == banner
        return
    with pytest.raises(NotReadyError) as stopped:
        check_cli('codex', cli, address)
    assert str(stopped.value) == (
        f'A build from an address needs Codex 0.157.0 or later, not {banner}. This one is {cli}. '
        'Install another with npm install -g @openai/codex, and put it first on your PATH. '
        'Or download the source yourself and give the build the folder.'
    )


@pytest.mark.parametrize(
    ('stack', 'wrong'),
    [
        (  # npm's Codex without its second package: Node prints its own version last.
            '  throw new Error(\n\n{}.\n    at codex.js:1\n\nNode.js v24.24.0',
            'Error: Missing optional dependency codex-x',
        ),
        (  # A command that Codex's sandbox does not find.
            "\nthread 'main' panicked at linux.rs:1:2:\n{}\nnote: run with `RUST_BACKTRACE=1` "
            'environment variable to display a backtrace',
            'Failed to execvp deepgym: No such file or directory (os error 2)',
        ),
        ('', 'nothing'),
    ],
    ids=['Node', 'Rust', 'silent'],
)
def test_what_is_wrong_is_said_and_not_the_end_of_a_stack(
    stack: str, wrong: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    text = f"cat >&2 <<'EOF'\n{stack.format(wrong)}\nEOF\nexit 1"
    with pytest.raises(NotReadyError) as stopped:
        check_cli('codex', _stand_in(tmp_path, monkeypatch, text), '/source')
    assert f'It says: {wrong}. This one is' in str(stopped.value)


def test_a_claude_code_whose_install_script_never_ran_is_said_with_the_way_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """npm 12 leaves this file in place of the program: a text for a shell, with no ``#!`` line.
    The same npm command without its last option would only leave it there again."""
    package = tmp_path.resolve() / 'lib/node_modules/@anthropic-ai/claude-code'
    placeholder = _file(package / 'bin/claude.exe', 'echo "Error: not installed." >&2\nexit 1\n')
    (tmp_path / 'bin').mkdir()
    (tmp_path / 'bin/claude').symlink_to(placeholder)
    source, out = _file(tmp_path / 'source.py'), tmp_path / 'out'
    monkeypatch.setattr('deepgym.factory.host_cli.check_cli', check_cli)
    monkeypatch.setenv('PATH', os.pathsep.join([str(tmp_path / 'bin'), os.environ['PATH']]))
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'not-a-real-key')
    command = ['deepgym', 'build', str(source), '--agent', 'claude', '--out', str(out)]
    monkeypatch.setattr(sys, 'argv', command)

    with pytest.raises(SystemExit) as stopped:
        main()

    assert stopped.value.code == 2 and not out.exists()
    said = capsys.readouterr().err
    assert said.startswith('Error: Claude Code does not start. ')
    assert f'Install another with {_LABELS["claude"][1]}, and put it first on your PATH.' in said


_ANOTHER = (
    'This one is {cli}. Install another with npm install -g @openai/codex, and put it first on '
)
_NO_COMMAND = 'Codex starts, but the commands of its agent do not start in its sandbox. It says: '


@pytest.mark.parametrize(
    ('system', 'kind', 'fails', 'said'),
    [
        ('linux', 'bwrap', '*', f'{_NO_COMMAND}bwrap: no codex. {_ANOTHER}your PATH.'),
        ('darwin', 'none', '*', f'{_NO_COMMAND}bwrap: no codex. {_ANOTHER}your PATH.'),
        ('linux', 'none', '*', f'{_NO_COMMAND}bwrap: no codex. Install bubblewrap.'),
        (
            'linux',
            'bwrap',
            '*"-- deepgym --version"',
            "The agent needs deepgym in Codex's sandbox, and it does not start there. It says: "
            'bwrap: no codex. Install DeepGym into an environment that python3 -m venv makes.',
        ),
    ],
    ids=['linux', 'macOS', 'no bubblewrap', 'deepgym alone'],
)
def test_a_sandbox_that_does_not_start_what_the_agent_needs_is_said_before_the_session(
    system: str,
    kind: str,
    fails: str,
    said: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """As with Codex 0.180.0 from bun on Linux: a whole session, and no gym."""
    text = (
        f'case "$*" in sandbox{fails}) echo "bwrap: no codex." >&2; exit 1;; esac; echo codex-cli'
    )
    cli = _stand_in(tmp_path, monkeypatch, text)
    monkeypatch.setattr('sys.platform', system)
    monkeypatch.setattr(builder_start, 'local_isolation_kind', lambda: kind)
    monkeypatch.setattr(builder_start, 'bwrap_help', lambda: 'Install bubblewrap')
    with pytest.raises(NotReadyError) as stopped:
        check_cli('codex', cli, '/source')
    assert str(stopped.value) == said.format(cli=cli)


@pytest.mark.parametrize('agent', ['claude', 'codex'])
@pytest.mark.parametrize(
    ('name', 'text'),
    [('mise', 'echo "Use the shims"'), ('volta-shim', 'echo "Use the shims" >&2; exit 126')],
)
def test_a_version_manager_in_place_of_the_cli_is_said_before_the_session(
    name: str, text: str, agent: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """mise and volta put links to themselves on PATH, by the names of what they would start. An
    npm command is no way out: with volta it only makes the link again."""
    cli = _stand_in(tmp_path, monkeypatch, text, name)
    with pytest.raises(NotReadyError) as stopped:
        check_cli(agent, cli, '/source')
    assert str(stopped.value) == (
        f'{agent} on your PATH leads to {cli}, which is not {_LABELS[agent][0]}: it says Use the '
        f'shims. Put the folder of the real {agent} first on your PATH. To find it, run mise which '
        f'{agent} or volta which {agent}.'
    )


def test_a_builds_folder_that_takes_no_record_is_said_before_the_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, builds_dir: Path
) -> None:
    builds_dir.touch()
    with pytest.raises(NotReadyError, match='DeepGym cannot write in .*/builds: '):
        check_cli('claude', _stand_in(tmp_path, monkeypatch, ''), '/source')


def test_a_script_in_front_that_hides_its_program_stops_a_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """With exit code 2, before anything of the build is made."""
    script = _file(tmp_path.resolve() / 'bin/codex', '#!/bin/sh\nexec node /x/codex.js "$@"\n')
    source, out = _file(tmp_path / 'source.py'), tmp_path / 'out'
    monkeypatch.setattr('deepgym.factory.host_cli.check_cli', check_cli)
    monkeypatch.setenv('PATH', os.pathsep.join([str(script.parent), os.environ['PATH']]))
    monkeypatch.setenv('OPENAI_API_KEY', 'not-a-real-key')
    command = ['deepgym', 'build', str(source), '--agent', 'codex', '--headless']
    monkeypatch.setattr(sys, 'argv', [*command, '--out', str(out)])

    with pytest.raises(SystemExit) as stopped:
        main()

    assert stopped.value.code == 2 and not out.exists()
    assert capsys.readouterr().err == (
        f'Error: codex on your PATH is a script, {script}. DeepGym starts Codex itself, because '
        'what a script adds could open its sandbox. Put the folder of the real codex first on your '
        'PATH, or install one with npm install -g @openai/codex and put that one first.\n'
    )
