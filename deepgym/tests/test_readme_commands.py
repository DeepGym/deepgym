"""The README's commands run as a reader pastes them into a terminal, and a shell takes those of
the docs and of CONTRIBUTING.md as they are meant."""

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
from deepgym.factory.builder_request import read_request
from tests.cli_relay_stand_ins import unreachable_url
from tests.test_qa_mutants import needs_sandbox

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / 'README.md').read_text(encoding='utf-8')
SHELL_BLOCK = re.compile(r'^ *```(?:bash|sh)\n(.*?)^ *```$', re.MULTILINE | re.DOTALL)

BLOCKS = SHELL_BLOCK.findall(README)
"""What each shell block of the README holds. The first is the Quickstart's."""


def _commands(blocks: list[str]) -> list[str]:
    """The commands of *blocks*, each on one line."""
    return [line for block in blocks for line in block.replace('\\\n', ' ').splitlines() if line]


COMMANDS = _commands(BLOCKS)

AS_IT_STANDS = re.compile(r"""(?:[\w ./:=,@+-]| && |"[^"$`\\!]*"|'[^']*')+""")
"""A line that bash and a Mac's zsh take alike. Everything else needs quotes or has no place there:
a comment, which zsh hands to the command as more arguments, a variable that nobody has set, a
``<placeholder>``, and ``deepgym[server]``, for which zsh looks among the files."""

TO_FILL_IN = re.compile(r'"\$\w+"|<\w[\w ]*>|(?<!\S)~(?=/)')
"""What another page, but never the README, may leave to the reader or the shell: a variable in
quotes, a ``<placeholder>`` and the home folder."""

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


def test_a_shell_takes_the_commands_of_the_other_pages_once_they_are_filled_in() -> None:
    mistaken = [
        f'{page.relative_to(ROOT.parent)}: {command}'
        for page in [ROOT.parent / '.github/CONTRIBUTING.md', *(ROOT / 'docs').rglob('*.md')]
        for command in _commands(SHELL_BLOCK.findall(page.read_text(encoding='utf-8')))
        if not AS_IT_STANDS.fullmatch(TO_FILL_IN.sub('filled in', command))
    ]

    assert mistaken == []


def test_the_start_page_has_a_command_for_each_thing_that_a_person_has() -> None:
    page = (ROOT / 'docs/start.md').read_text(encoding='utf-8')
    ways = dict(re.findall(r'^- \*\*(.+):\*\* `deepgym (.+)`\\$', page, re.MULTILINE))
    (words,) = re.findall(r'`--request "(.+?)"`', page)

    assert len(ways) == len(re.findall(r'^- \*\*', page, re.MULTILINE))
    assert 'Records, rules and past decisions' in ways
    for command in ways.values():
        _build_parser().parse_args(shlex.split(command))
    assert read_request(words).origin == 'the command line'  # Not a file that is not there.


def test_the_build_page_has_its_first_command_without_docker_beside_it() -> None:
    page = (ROOT / 'docs/authoring/build-with-an-agent.md').read_text(encoding='utf-8')
    first, beside = (
        _build_parser().parse_args(shlex.split(block.splitlines()[0])[1:])
        for block in SHELL_BLOCK.findall(page)[:2]
    )

    assert (beside.source, beside.agent) == (first.source, first.agent)
    assert beside.mode == 'local' and beside.unsafe_local_qa


def test_every_block_is_one_that_these_tests_read() -> None:
    fences = re.findall(r'^\s*(?:```|~~~)', README, re.MULTILINE)

    assert len(fences) == 2 * len(BLOCKS), 'start each block with ```bash'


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
