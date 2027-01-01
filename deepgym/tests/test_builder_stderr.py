"""What the CLI of a headless build says on stderr reaches the person as it comes, but for Claude
Code's advice to press Ctrl-C while it waits for a command: that would end the whole build."""

import contextlib
import json
import os
import pty
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from deepgym.factory.stand_in_model import stand_in
from tests.test_builder_process import _builder_env
from tests.test_builder_reads_cli import _cli, _record, pytestmark, source

__all__ = ['pytestmark', 'source']  # Fixtures, bound here so pytest finds them.
# A builder: it runs the CLI that argv[1] holds with its environment, headless or not, and goes on.
_BUILDER = """import json, sys
from pathlib import Path
from deepgym.factory.builder_process import run_cli
argv, env, headless = json.loads(sys.argv[1])
done = run_cli(argv, Path.cwd(), env, headless=headless)
print('The build goes on.', file=sys.stderr)
sys.exit(done.returncode)
"""
_CLAUDE = ('--output-format', 'stream-json')
_CODEX = ('exec', '--json')


def _own(code: str, *options: str) -> list[str]:
    """A program of ours in place of the CLI that starts with *options*."""
    return [sys.executable, '-c', f'import os, sys, time\nsay = sys.stderr.write\n{code}', *options]


def _builder(
    argv: list[str], env: dict[str, str], first: str = '', *, headless: bool = True
) -> list[str]:
    return [sys.executable, '-c', first + _BUILDER, json.dumps([argv, env, headless])]


def _at_a_terminal(
    argv: list[str],
    cwd: Path,
    env: dict[str, str],
    seen: Callable[[str], object] = str,
    *,
    headless: bool = True,
) -> tuple[int, str]:
    """Run the CLI *argv* in a builder whose stderr is a terminal. Return its exit code and what the
    terminal showed. *seen* gets that too, each time there is more."""
    ours, its_end = pty.openpty()
    said = b''
    command = _builder(argv, env, headless=headless)
    with subprocess.Popen(
        command, cwd=cwd, env=_builder_env(), stdout=subprocess.DEVNULL, stderr=its_end
    ) as builder:
        os.close(its_end)
        with contextlib.suppress(OSError):  # On Linux a terminal that nobody holds is an error.
            while piece := os.read(ours, 65536):
                said += piece
                seen(said.decode(errors='replace'))
    os.close(ours)
    # A terminal ends a line with \r\n, and with \r\r\n on a Mac if it was full in between.
    return builder.returncode, said.decode().replace('\r', '')


def test_claude_code_names_no_ctrl_c_while_it_waits_for_a_command(
    source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _cli('claude')
    workspace, argv, env = _record('claude', source, tmp_path, monkeypatch)
    check = {'command': 'sleep 8; touch checked', 'description': 'A check'}  # It says so after 5 s.
    with stand_in(('Bash', check | {'run_in_background': True})) as model:
        # The keychain item named after the build's config folder, never the host's login.
        own = {'CLAUDE_SECURESTORAGE_CONFIG_DIR': env['CLAUDE_CONFIG_DIR']}
        code, said = _at_a_terminal(argv, workspace, env | model | own)
    shutil.rmtree(env['CLAUDE_CODE_TMPDIR'], ignore_errors=True)

    assert (code, (workspace / 'checked').exists()) == (0, True)  # It waited for the command.
    assert 'ctrl+c' not in said


def test_each_line_of_claude_code_comes_at_once_and_the_last_before_the_build_goes_on(
    tmp_path: Path,
) -> None:
    seen = tmp_path / 'seen'
    cli = """say('Error: first\\n')
for _ in range(600):
    if os.path.exists('seen'):
        say(''.join(f'line {n}\\n' for n in range(5000)) + 'the last words')
        sys.exit(3)
    time.sleep(0.05)
"""

    def touch(said: str) -> None:
        if 'first' in said:
            seen.touch()

    code, said = _at_a_terminal(_own(cli, *_CLAUDE), tmp_path, dict(os.environ), touch)

    lines = ''.join(f'line {n}\n' for n in range(5000))
    assert said == f'Error: first\n{lines}the last wordsThe build goes on.\n'
    assert code == 3


@pytest.mark.parametrize('headless', [True, False])
def test_only_a_headless_cli_gets_a_pipe_for_stderr(headless: bool, tmp_path: Path) -> None:
    cli = _own('say(f"{os.isatty(2)}\\n")')

    _, said = _at_a_terminal(cli, tmp_path, dict(os.environ), headless=headless)
    assert said.startswith(f'{not headless}\n')


@pytest.mark.parametrize('options', [_CLAUDE, _CODEX], ids=['claude', 'codex'])
def test_the_cli_works_on_when_nobody_reads_the_stderr_of_the_build(
    options: tuple[str, ...], tmp_path: Path
) -> None:
    """More than a pipe holds: it would wait for a reader for good."""
    cli = _own('say("a line\\n" * 50_000)\nopen("done", "w").close()', *options)
    reader, unread = os.pipe()
    os.close(reader)
    try:
        builder = _builder(cli, dict(os.environ))
        subprocess.run(builder, cwd=tmp_path, env=_builder_env(), stderr=unread, timeout=60)
    finally:
        os.close(unread)

    assert (tmp_path / 'done').exists()


def test_a_process_that_keeps_the_stderr_of_claude_code_does_not_hold_up_the_build(
    tmp_path: Path,
) -> None:
    """It has left the CLI's group, so nothing ends it."""
    short = 'from deepgym.factory import builder_process\nbuilder_process._DRAIN_SECONDS = 0.5\n'
    stays = '["sleep", "30"], stdout=subprocess.DEVNULL, start_new_session=True'
    cli = _own(f'import subprocess\nsubprocess.Popen({stays})\nsay("Error\\n")', *_CLAUDE)
    builder = _builder(cli, dict(os.environ), short)

    done = subprocess.run(
        builder, cwd=tmp_path, env=_builder_env(), stderr=subprocess.PIPE, timeout=25
    )

    assert done.stderr == b'Error\nThe build goes on.\n'
