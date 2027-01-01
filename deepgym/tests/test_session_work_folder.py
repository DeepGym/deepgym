"""A session goes on and is graded, whatever has become of its work folder."""

from __future__ import annotations

import os
import shlex
import subprocess
import tempfile
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import Mock

import pytest

from deepgym.exceptions import VerifierError
from deepgym.models import Action, MultiTurnEnvironment, Observation, RunResult
from deepgym.sandboxes import ExecResult
from deepgym.session import LocalBackend, SandboxBackend, Session
from tests.local_box import DAYTONA, E2B, LocalBox, local_box_backend

_Backend = LocalBackend | SandboxBackend
_LEAVES = {
    'nothing': 'rm -rf HERE',
    'another name': 'mv HERE HERE-old',
    'a file': 'rm -rf HERE; echo mine > HERE',
    'a link to nothing': 'rm -rf HERE; ln -s /nowhere/at/all HERE',
    'a link to itself': 'rm -rf HERE; ln -s HERE HERE',
}
"""What an agent's command can leave in the place of its work folder, which is HERE."""
_ANSWER = 'printf 42 > answer'


def _verifier(right: str) -> str:
    verdict = '{"score": float(right), "passed": right}'
    return f'import json, os\nright = {right}\nprint(json.dumps({verdict}))\n'


_REPLY = _verifier('open(os.environ["DEEPGYM_FINAL_REPLY"]).read() == "42"')
_FILE = _verifier('open("answer").read() == "42"')

leaves_no_folder = pytest.mark.parametrize('leaves', _LEAVES.values(), ids=_LEAVES)


@pytest.fixture
def local(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[LocalBackend]:
    monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path))
    yield (backend := LocalBackend())
    backend.close()


@pytest.fixture(params=['local', 'sh', 'e2b', 'daytona', 'own namespace'])
def backend(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> _Backend:
    if request.param == 'local':
        return request.getfixturevalue('local')
    start = {'e2b': E2B, 'daytona': DAYTONA}.get(request.param, ('/bin/sh', '-c'))
    if not Path(start[0]).exists():
        pytest.skip(f'needs {start[0]}')
    sandbox, _ = local_box_backend(tmp_path, monkeypatch, start)
    if request.param == 'own namespace':  # as with `env --chdir`, which a Mac doesn't have
        enters = """/bin/sh -c 'cd "$0" && unset OLDPWD && exec "$@"'"""
        sandbox._as_agent_in_workdir = f'{enters} {sandbox._workdir}'
    return sandbox


def _folder(backend: _Backend) -> Path:
    return backend._dir if isinstance(backend, LocalBackend) else Path(backend._workdir)


def _bash(backend: _Backend, command: str) -> Action:
    """A *command* of the agent's, with the path of its work folder for HERE."""
    here = shlex.quote(str(_folder(backend)))
    return Action(action_type='bash', content=command.replace('HERE', here))


def _play(
    backend: _Backend, check: str, *actions: Action | str, **env: object
) -> tuple[list[Observation], RunResult]:
    """What the agent saw after each of its *actions*, a text for one of bash, and the grade."""
    session = Session(MultiTurnEnvironment(task='t', final_verifier_code=check, **env), backend)
    session.start()
    sent = [_bash(backend, action) if isinstance(action, str) else action for action in actions]
    return [session.step(action).observation for action in sent], session.score()


def _note(backend: _Backend) -> str:
    place = f'The working directory {_folder(backend)}'
    return f'[{place} was no longer there. An empty one is in its place now.]\n'


@leaves_no_folder
@pytest.mark.parametrize(('reply', 'score'), [('42', 1.0), ('41', 0.0)])
def test_it_is_graded(backend: _Backend, leaves: str, reply: str, score: float) -> None:
    _, result = _play(backend, _REPLY, leaves, Action(action_type='done', content=reply))

    assert (result.has_verdict, result.score, result.error_type) == (True, score, None)


@leaves_no_folder
def test_what_was_in_it_is_missing(backend: _Backend, leaves: str) -> None:
    _, result = _play(backend, _FILE, _ANSWER, leaves)

    assert (result.has_verdict, result.score, result.error_type) == (True, 0.0, 'solution_error')


@leaves_no_folder
def test_the_next_command_runs_in_an_empty_one_and_says_so(backend: _Backend, leaves: str) -> None:
    rights = _folder(backend).stat().st_mode

    seen, result = _play(backend, _FILE, f'touch old; {leaves}', 'pwd; ls -A', _ANSWER)

    assert [said.content for said in seen[1:]] == [f'{_note(backend)}{_folder(backend)}\n', '']
    assert seen[1].metadata == {'exit_code': 0} and result.score == 1.0
    assert _folder(backend).stat().st_mode == rights


def test_a_long_command_says_so_too(backend: _Backend) -> None:
    seen, _ = _play(backend, _REPLY, _LEAVES['nothing'], f'echo said; : {"x" * 40_000}')

    assert seen[1].content == f'{_note(backend)}said\n'


@pytest.mark.parametrize('more', ['', f'; : {"x" * 40_000}'], ids=['short', 'long'])
def test_a_command_takes_the_place_of_roots_shell_if_that_is_bash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, more: str
) -> None:
    """The SIGKILL of a time limit comes only to one that is the program that was started."""
    backend, _ = local_box_backend(tmp_path, monkeypatch, ('/bin/bash', '-c'))

    assert backend.exec(f'echo $PPID{more}', 30).output == f'{os.getpid()}\n'


def test_the_folder_above_it_is_made_too(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    backend, _ = local_box_backend(tmp_path, monkeypatch)
    backend._workdir = str(tmp_path / 'above' / 'work')

    seen, result = _play(backend, _FILE, _ANSWER)

    assert seen[0].content == _note(backend) and result.score == 1.0


_MOVES = 'mv HERE HERE-old; ln -s HERE-old HERE'


def test_a_link_to_a_folder_leads_there_in_local_mode(local: LocalBackend) -> None:
    seen, result = _play(local, _FILE, _ANSWER, _MOVES, 'cat answer; pwd -P')

    assert seen[2].content == f'42{local._dir}-old\n'
    assert local._dir.is_symlink() and result.score == 1.0


class InTmp(LocalBox):
    """In /tmp, Linux lets root follow no link that is somebody else's."""

    def exec(self, command: str, *, cwd: str = '/', **options: object) -> ExecResult:
        if self.live:
            if Path(cwd).is_symlink():
                raise PermissionError(cwd)
            refuses = 'cd() { [ ! -L "$1" ] && command cd "$1"; }; '
            command = refuses + command.replace("/bin/sh -c '", f"/bin/sh -c '{refuses}", 1)
        return super().exec(command, cwd=cwd, **options)


def test_in_the_tmp_of_a_sandbox_it_is_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr('tests.local_box.LocalBox', InTmp)
    backend, _ = local_box_backend(tmp_path, monkeypatch)

    seen, result = _play(backend, _FILE, _ANSWER, _MOVES, 'pwd -P; ls -A')

    assert seen[2].content == f'{_note(backend)}{_folder(backend).resolve()}\n'
    assert not _folder(backend).is_symlink() and result.score == 0.0


def test_one_that_is_there_stays_as_it_is(backend: _Backend) -> None:
    before = _folder(backend).stat()

    seen, result = _play(backend, _FILE, _ANSWER, 'pwd; echo "${OLDPWD-none}"; ls -A')

    assert seen[1].content == f'{_folder(backend)}\nnone\nanswer\n' and result.score == 1.0
    after = _folder(backend).stat()
    assert (after.st_ino, after.st_mode) == (before.st_ino, before.st_mode)


@pytest.mark.parametrize('leaves', ['true', *_LEAVES.values()], ids=['itself', *_LEAVES])
def test_the_sandbox_is_asked_no_more_often(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, leaves: str
) -> None:
    backend, box = local_box_backend(tmp_path, monkeypatch)

    _play(backend, _REPLY, leaves, 'true')

    assert len(box.printed) == 3  # The two commands and the verifier.


@pytest.mark.parametrize('what', ['nothing', 'a file'])
def test_only_the_agent_changes_what_is_in_its_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, what: str
) -> None:
    """Root could follow a link of the agent's on the way there."""
    backend, _ = local_box_backend(tmp_path, monkeypatch)
    backend._agent_drop = 'false'

    seen, _ = _play(backend, _REPLY, _LEAVES[what], 'true')

    assert seen[1].metadata == {'exit_code': 126}
    assert _folder(backend).is_file() is (what == 'a file') and not _folder(backend).is_dir()


def test_a_step_verifier_starts_in_an_empty_one_too(backend: _Backend) -> None:
    check = 'import os; print(float(os.listdir() == [os.environ["STEP_OUTPUT_PATH"]]))'
    env = MultiTurnEnvironment(task='t', step_verifier_code=check, final_verifier_code=_REPLY)
    (session := Session(env, backend)).start()

    step = session.step(_bash(backend, f'touch old; {_LEAVES["nothing"]}'))

    assert step.reward == 1.0 and session.score().has_verdict


def test_a_verifier_prints_only_its_own_words(backend: _Backend) -> None:
    backend.exec(_bash(backend, _LEAVES['nothing']).content, 30)

    assert backend.verify('print("said")', 30).stdout == 'said\n'


closed_to_us = pytest.mark.skipif(os.geteuid() == 0, reason='no folder is closed to root')


@closed_to_us
def test_a_closed_one_is_opened_in_local_mode(local: LocalBackend) -> None:
    """The agent's user can open it again, and is the verifier's too. So what is in it counts."""
    seen, result = _play(local, _FILE, _ANSWER, 'chmod 000 HERE', 'cat answer', 'chmod 000 HERE')

    note = f'[The working directory {local._dir} was closed. It is open again now.]\n'
    assert seen[2].content == f'{note}42' and result.score == 1.0


@closed_to_us
def test_a_closed_one_elsewhere_stays_closed(local: LocalBackend) -> None:
    moves = 'mv HERE HERE-old; chmod 000 HERE-old; ln -s HERE-old HERE'

    seen, _ = _play(local, _REPLY, moves, 'ls -ld HERE-old | cut -c1-10')

    assert seen[1].content == f'{_note(local)}d---------\n' and not local._dir.is_symlink()


@pytest.fixture
def blocked(backend: _Backend, tmp_path: Path) -> tuple[_Backend, str]:
    """A backend, and a command of its agent's after which no folder can be put in the place of its
    work folder: the folder above it is a file then."""
    above = tmp_path.resolve() / 'above'
    (work := above / 'work').mkdir(parents=True)
    if isinstance(backend, LocalBackend):
        backend._dir.rmdir()
        backend._dir = work
    else:
        old, backend._workdir = backend._workdir, str(work)
        backend._as_agent_in_workdir = backend._as_agent_in_workdir.replace(old, str(work))
    return backend, f'rm -rf {above}; echo mine > {above}'


def test_if_there_can_be_none_the_agent_is_told_and_gets_a_0(blocked: tuple[_Backend, str]) -> None:
    backend, blocks = blocked

    seen, result = _play(backend, _REPLY, blocks, 'echo said')

    assert seen[1].content.startswith('Not run: the working directory is gone, and no empty one')
    assert seen[1].metadata == {'exit_code': 126}
    assert (result.has_verdict, result.score) == (True, 0.0)
    assert result.error_type == 'policy_sandbox_failure'


def test_before_the_agent_has_acted_that_gives_no_verdict(blocked: tuple[_Backend, str]) -> None:
    backend, blocks = blocked
    backend.exec(blocks, 30)

    with pytest.raises(VerifierError, match='the working directory is gone'):
        _play(backend, _REPLY)


def test_one_that_goes_again_at_once_ends_the_same_way(
    local: LocalBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As with a loop that the agent left running."""
    monkeypatch.setattr(local, '_ready_dir', lambda: '')

    seen, result = _play(local, _REPLY, _LEAVES['nothing'], 'echo said')

    assert seen[1].metadata == {'exit_code': 126}
    assert (result.score, result.error_type) == (0.0, 'policy_sandbox_failure')


def test_a_bash_that_does_not_start_is_still_an_error(
    local: LocalBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = FileNotFoundError(2, 'No such file or directory', 'bash')
    monkeypatch.setattr(subprocess, 'Popen', Mock(side_effect=missing))

    with pytest.raises(FileNotFoundError):
        local.exec('true', 30)
