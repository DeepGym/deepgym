"""An image that starts as a user of its own: setup needs root, and says what to do about it."""

import shlex
import subprocess
from pathlib import Path

import pytest

from deepgym.judge import SANDBOX_ROOT, SANDBOX_SETUP, SOLVER_USER
from deepgym.session import SandboxBackend
from tests.test_sandboxes import _USERS, FakeSandbox

SAID = (
    'the image starts as its user {0}, and setup needs root. Put USER root right below the last '
    "FROM in its Dockerfile, and take out the USER lines after it. If the image isn't yours, write "
    'a Dockerfile with FROM and its name, then USER root. What was installed for {0} alone, such '
    'as with pip, is then missing for the agent and the tests\n'
)


def starts(setup: str) -> str:
    """The lines with which *setup* makes sure that it is root, and a word if they let it go on."""
    if setup == 'judge':
        script, until = SANDBOX_SETUP, f'\nid {SOLVER_USER}'
        begin, says = script.index('\nfolders='), 'went on: $SUDO'
    else:
        box = FakeSandbox(network_blocked=True, answers=[_USERS])
        SandboxBackend(box)
        script, until = shlex.split(box.commands[0])[-1], '\ncommand -v setpriv'
        begin, says = script.index('\n[ "$(id -u)"'), 'went on: '
    return f'set -eu{script[begin : script.index(until, begin)]}\necho "{says}"'


def run(script: str, folder: Path, **programs: str) -> tuple[int, str, str]:
    """How *script* ends, what it prints and what of that are errors, where there are only these
    *programs*, each a line of shell. This machine's own, such as its sudo, are out of reach."""
    for name, line in programs.items():
        (folder / name).write_text(f'#!/bin/sh\n{line}\n')
        (folder / name).chmod(0o755)
    env = {'PATH': str(folder), 'SUDO': 'doas'}  # An image may set that one for its own scripts.
    done = subprocess.run(['/bin/sh', '-c', script], env=env, capture_output=True, text=True)
    return done.returncode, done.stdout, done.stderr


@pytest.mark.parametrize('setup', ['judge', 'session'])
@pytest.mark.parametrize('sudo', [None, 'echo "sudo: no new privileges" >&2; exit 1'])
@pytest.mark.parametrize(
    ('name', 'says'), [('dev', 'echo dev'), ('1000', 'echo "id: it has no name" >&2; exit 1')]
)
def test_a_setup_that_is_not_root_says_what_to_do(
    tmp_path: Path, setup: str, sudo: str | None, name: str, says: str
) -> None:
    programs = {'id': f'if [ "$1" = -u ]; then echo 1000; else {says}; fi'}
    if sudo:
        programs['sudo'] = sudo
    assert run(starts(setup), tmp_path, **programs) == (1, '', SAID.format(name))


@pytest.mark.parametrize('setup', ['judge', 'session'])
def test_root_goes_on(tmp_path: Path, setup: str) -> None:
    assert run(starts(setup), tmp_path, id='echo 0') == (0, 'went on: \n', '')


def test_the_judge_goes_on_with_a_sudo_that_allows_only_what_setup_needs(tmp_path: Path) -> None:
    """Of an image's own user in an Apple container, say. In Docker no sudo works."""
    assert '\n$SUDO mkdir -p $folders\n' in SANDBOX_SETUP
    folders = [f'{SANDBOX_ROOT}/{name}' for name in ('judge', 'runtime', 'solution', 'tmp')]
    allowed = f'[ "$#: $*" = "7: {shlex.join(["-n", "mkdir", "-p", *folders])}" ]'
    sudo = f'{allowed} || {{ echo "sudo: not allowed" >&2; exit 1; }}'
    found = run(starts('judge'), tmp_path, id='echo 1000', sudo=sudo)
    assert found == (0, 'went on: sudo -n\n', '')
