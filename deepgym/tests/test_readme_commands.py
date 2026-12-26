"""The README's commands run as a reader pastes them into a terminal."""

import os
import re
import shlex
import signal
import subprocess
import sys
import time
from importlib.metadata import metadata
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import pytest

from deepgym.cli import _build_parser
from deepgym.console.job_agents import AGENTS
from deepgym.console.security import TOKEN_HEADER
from deepgym.factory.builder import check_agent
from tests.cli_relay_stand_ins import unreachable_url
from tests.test_qa_mutants import needs_sandbox

README = (Path(__file__).resolve().parents[1] / 'README.md').read_text(encoding='utf-8')

BLOCKS = re.findall(r'^```(?:bash|sh)\n(.*?)^```$', README, re.MULTILINE | re.DOTALL)
"""What each shell block of the README holds. The first is the Quickstart's."""

COMMANDS = [line for block in BLOCKS for line in block.replace('\\\n', ' ').splitlines() if line]

AS_IT_STANDS = re.compile(r"""(?:[\w ./:=,@+-]|"[^"$`\\!]*"|'[^']*')+""")
"""A line that bash and a Mac's zsh take alike. Everything else needs quotes or has no place there:
a comment, which zsh hands to the command as more arguments, a variable that nobody has set, a
``<placeholder>``, and ``deepgym[server]``, for which zsh looks among the files."""

STAND_INS = """
set -e
pip() {
  echo "pip $* in ${VIRTUAL_ENV:-no environment}"
  test "$*" = 'install deepgym[server]' && test "$VIRTUAL_ENV" -ef .venv
}
deepgym() {
  if [ "$*" = console ]; then command deepgym console --port "$PORT"; else command deepgym "$@"; fi
}
"""
"""What the test puts in place of two things: the download, since this Python has the package,
and the port of the DeepGym UI, which another program may hold on this machine."""


def test_a_command_block_holds_nothing_but_commands() -> None:
    assert [line for line in COMMANDS if not AS_IT_STANDS.fullmatch(line)] == []
    assert {line.split()[0] for line in COMMANDS} <= {'deepgym', 'pip', 'python3', 'source'}


def test_every_block_is_one_that_these_tests_read() -> None:
    fences = re.findall(r'^\s*(?:```|~~~)', README, re.MULTILINE)

    assert len(fences) == 2 * len(BLOCKS), 'start each block with ```bash, not indented'


@needs_sandbox
def test_the_quickstart_runs_as_pasted(tmp_path: Path) -> None:
    url = unreachable_url()
    env = {
        **os.environ,
        'HOME': str(tmp_path),
        'PATH': f'{Path(sys.executable).parent}:{os.environ["PATH"]}',
        'PORT': str(urlsplit(url).port),
        'DEEPGYM_CONSOLE_TOKEN': 'test-token',
    }
    printed = tmp_path / 'printed.txt'
    with printed.open('w') as out:
        shell = subprocess.Popen(
            ['bash', '-c', STAND_INS + BLOCKS[0]],
            cwd=tmp_path,
            env=env,
            stdout=out,
            stderr=out,
            start_new_session=True,
        )
    try:
        listed = _gyms_in_the_ui(url, shell)
    finally:
        if shell.poll() is None:
            os.killpg(shell.pid, signal.SIGTERM)
            shell.wait()

    assert listed == ['local/my_gym'], printed.read_text()


def _gyms_in_the_ui(url: str, shell: subprocess.Popen[bytes]) -> list[str] | None:
    """The ids of the gyms the DeepGym UI at *url* lists once it is up, or None if *shell*, which
    starts it, ends before."""
    deadline = time.monotonic() + 300
    while shell.poll() is None and time.monotonic() < deadline:
        try:
            answer = httpx.get(
                f'{url}/api/environments', headers={TOKEN_HEADER: 'test-token'}, trust_env=False
            )
        except httpx.TransportError:
            time.sleep(0.2)
            continue
        return [gym['id'] for gym in answer.raise_for_status().json()]
    return None


@pytest.mark.parametrize(
    'command', [command for command in COMMANDS if command.startswith('deepgym ')]
)
def test_the_cli_takes_each_command(command: str) -> None:
    args = _build_parser().parse_args(shlex.split(command)[1:])

    if args.command == 'build':
        check_agent(args.agent, args.headless)
    if args.command == 'screen':
        assert args.agent in AGENTS


def test_the_address_and_the_extras_it_names_exist() -> None:
    console = _build_parser().parse_args(['console'])

    assert re.findall(r'http://127[\d.:]+', README) == [f'http://{console.host}:{console.port}']
    extras = set(','.join(re.findall(r'deepgym\[([\w,-]+)\]', README)).split(','))
    assert extras <= set(metadata('deepgym').get_all('Provides-Extra'))
