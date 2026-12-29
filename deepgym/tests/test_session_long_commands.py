"""An agent's bash command runs whatever its length, in a local session and in a sandbox."""

from __future__ import annotations

import subprocess
from bisect import bisect_left
from collections.abc import Iterator
from pathlib import Path

import pytest

from deepgym import Action, MultiTurnEnvironment
from deepgym.sandboxes import SandboxTimeoutError
from deepgym.session import (
    _COMMAND_ON_STDIN,
    LocalBackend,
    SandboxBackend,
    Session,
    _fits_command_line,
)
from tests.local_box import local_box_backend
from tests.test_sandboxes import _USERS, FakeSandbox

ENV = MultiTurnEnvironment(task='t', final_verifier_code='print(1)')
LINE = 'it\'s $HOME, `id` and "q" \\n: é 日本\r\n'
LONG = 40_000  # of these lines are 1.4 MB, which no command line takes, on macOS neither


@pytest.fixture(params=['local', 'sandbox'])
def session(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Session]:
    if request.param == 'local':
        backend = LocalBackend()
    else:
        backend, _ = local_box_backend(tmp_path, monkeypatch)
    with Session(ENV, backend) as opened:
        opened.start()
        yield opened


def _step(session: Session, command: str) -> tuple[str, int]:
    """What the agent sees of *command*, and its exit code."""
    seen = session.step(Action(action_type='bash', content=command)).observation
    return seen.content, seen.metadata['exit_code']


def test_a_long_command_runs_as_a_short_one(session: Session) -> None:
    """Its input is /dev/null, it finds no file of ours, and its exit code comes back."""

    def writes(text: str) -> str:
        looks = 'cat; test -c /dev/stdin; echo "$? $0 $#"; ls -A; (exit 3)'
        return f"cat > big.txt <<'END'\n{text}END\n{looks}\n"

    assert _step(session, writes(LINE)) == ('0 bash 0\nbig.txt\n', 3)
    assert _step(session, writes(LINE * LONG)) == ('0 bash 0\nbig.txt\n', 3)
    folder, _ = _step(session, 'pwd')
    whole = Path(folder.strip(), 'big.txt').read_bytes() == (LINE * LONG).encode()
    assert whole


@pytest.mark.parametrize(('word', 'said'), [('a\0b', 'ab'), ('a\ud83db', 'a\ufffdb')])
def test_a_command_may_have_what_no_command_line_takes(
    session: Session, word: str, said: str
) -> None:
    text, exit_code = _step(session, f'echo {word}; exit 3')

    assert (text.splitlines()[0], exit_code) == (said, 3)


def test_a_command_of_the_environment_may_have_it_too(session: Session) -> None:
    """Such as its setup script, which is no action: a half of a character reads as '?' there."""
    assert session._backend.exec('echo a\ud83db; exit 3', 10) == (3, 'a?b\n')


@pytest.mark.parametrize('session', ['sandbox'], indirect=True)
def test_the_file_of_a_long_command_is_gone_when_it_starts(
    session: Session, tmp_path: Path
) -> None:
    assert _step(session, f'ls -A {tmp_path}/staging; : {"x" * LONG}') == ('', 0)
    assert session._backend._sandbox.uploads[-1].startswith(f'{tmp_path}/staging/')


def test_a_long_command_runs_as_the_agent_offline_and_with_its_limit() -> None:
    box = FakeSandbox(False, [_USERS])
    backend = SandboxBackend(box)
    sent: list[bytes] = []
    box.upload = lambda content, path: sent.append(content)  # type: ignore[method-assign]
    backend.agent_tasks = 7

    backend.exec('true', 60)
    as_agent, *_ = box.commands[-1].partition(' bash -c ')
    backend.exec(f'true; : {"x" * LONG}', 60)

    assert ' --net=' in as_agent
    assert box.commands[-1].partition(' bash -c ')[0].endswith(f'; {as_agent}')
    assert sent[0].startswith(b'ulimit -u 7 || exit 125\ntrue; ')


def test_a_command_that_cant_be_read_is_an_error() -> None:
    with_a_folder = f'exec < /; {_COMMAND_ON_STDIN}'
    ran = subprocess.run(['bash', '-c', with_a_folder], capture_output=True)

    assert ran.returncode != 0


def test_a_long_command_has_a_time_limit() -> None:
    backend = LocalBackend()
    try:
        with pytest.raises(SandboxTimeoutError):
            backend.exec(f'sleep 20; : {"x" * LONG}', 1)
    finally:
        backend.close()


@pytest.mark.parametrize('letter', ['a', "'", '\U00020000'], ids=['a', 'quote', 'four-bytes'])
@pytest.mark.parametrize('provider', ['docker', 'modal', 'e2b', 'daytona'])
def test_what_goes_on_a_command_line_fits_the_providers(provider: str, letter: str) -> None:
    box = FakeSandbox(False, [_USERS])  # its session has the longest prefix
    backend = SandboxBackend(box)
    staged = len(box.uploads)
    too_long = bisect_left(range(LONG), True, key=lambda n: not _fits_command_line(letter * n))
    backend.exec(letter * (too_long - 1), 60)
    assert len(box.uploads) == staged

    line = _as_sent(box.commands[-1], provider)
    if provider == 'modal':  # its client counts characters, those of `/bin/sh -c` too
        assert len(line) < 65_536 - len('/bin/sh-c')
    else:  # Linux counts the bytes of each argument, and one more for its end
        assert len(line.encode()) < 131_072

    backend.exec(letter * too_long, 60)
    assert len(box.uploads) == staged + 1


def _as_sent(command: str, provider: str) -> str:
    """The longest argument that a program gets when *provider* runs *command*."""
    if provider == 'e2b':
        pytest.importorskip('e2b')
        from deepgym.sandboxes.e2b.exec_output import new_record, program_call, wrapped

        return wrapped(program_call(command, 60), new_record(), [new_record()])
    if provider == 'daytona':
        pytest.importorskip('daytona')
        from deepgym.sandboxes.daytona.sandbox import _timed

        return _timed(command, 60, 'sudo ')[0]
    return command
