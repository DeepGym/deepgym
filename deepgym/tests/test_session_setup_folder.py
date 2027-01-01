"""If the setup of an environment leaves no work folder, no empty one takes its place."""

from __future__ import annotations

from pathlib import Path

import pytest

from deepgym.models import Action, MultiTurnEnvironment
from deepgym.session import LocalBackend, SandboxBackend, Session
from tests.local_box import local_box_backend
from tests.test_session_work_folder import (
    _ANSWER,
    _FILE,
    _LEAVES,
    _MOVES,
    _REPLY,
    InTmp,
    _bash,
    _folder,
    _play,
    closed_to_us,
    leaves_no_folder,
    local,  # noqa: F401
)

_Backend = LocalBackend | SandboxBackend
_REMOVES = _LEAVES['nothing']
_SAYS_42 = Action(action_type='done', content='42')


@pytest.fixture
def sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SandboxBackend:
    return local_box_backend(tmp_path, monkeypatch)[0]


@pytest.fixture(params=['local', 'sandbox'])
def backend(request: pytest.FixtureRequest) -> _Backend:
    return request.getfixturevalue(request.param)


@leaves_no_folder
@pytest.mark.parametrize('first', [_ANSWER, _SAYS_42], ids=['a command', 'the reply'])
def test_without_a_folder_nothing_starts(
    backend: _Backend, leaves: str, first: Action | str
) -> None:
    """So the agent gets neither a 0 nor a 1 for a mistake of the environment."""
    with pytest.raises(OSError):
        _play(backend, _REPLY, first, setup_script=_bash(backend, leaves).content)

    assert not _folder(backend).is_dir()


@pytest.mark.parametrize('part', ['root_service_start', 'setup_script', 'setup_code'])
def test_each_part_of_the_setup_can_be_the_one(sandbox: SandboxBackend, part: str) -> None:
    removes = _bash(sandbox, _REMOVES).content
    if part == 'setup_code':
        removes = f'import os; os.system({removes!r})'

    with pytest.raises(OSError):
        _play(sandbox, _REPLY, _SAYS_42, **{part: removes})


def test_a_script_does_not_run_if_roots_part_removed_the_folder(sandbox: SandboxBackend) -> None:
    removes = _bash(sandbox, _REMOVES).content

    with pytest.raises(OSError):
        _play(sandbox, _REPLY, root_service_start=removes, setup_script=_ANSWER)

    assert not _folder(sandbox).exists()


@pytest.mark.parametrize(('answer', 'score'), [('42', 1.0), ('41', 0.0)])
@pytest.mark.parametrize('by', ['write_file', 'code', 'another process'])
def test_with_a_folder_that_is_made_later_it_is_graded(
    backend: _Backend, by: str, answer: str, score: float
) -> None:
    removes = _bash(backend, _REMOVES).content
    env = MultiTurnEnvironment(task='t', setup_script=removes, final_verifier_code=_FILE)
    (session := Session(env, backend)).start()
    makes = {
        'write_file': Action(action_type='write_file', path='answer', content=answer),
        'code': Action(action_type='code', content=f'open("answer", "w").write("{answer}")'),
        'another process': _bash(backend, f'printf {answer} > answer'),
    }

    if by == 'another process':
        _folder(backend).mkdir()
    session.step(makes[by])

    assert session.score().score == score


def test_the_session_puts_none_there_later_either(backend: _Backend) -> None:
    writes = Action(action_type='write_file', path='answer', content='42')
    removes = _bash(backend, _REMOVES).content

    with pytest.raises(OSError):
        _play(backend, _REPLY, writes, removes, _SAYS_42, setup_script=removes)


@pytest.mark.parametrize('part', [{'files': {'answer': '42'}}, {'setup_code': 'print(1)'}])
def test_a_later_part_of_the_setup_can_make_the_folder_again(
    sandbox: SandboxBackend, part: dict[str, object]
) -> None:
    removes = _bash(sandbox, _REMOVES).content

    _, result = _play(sandbox, _REPLY, removes, _SAYS_42, root_service_start=removes, **part)

    assert result.score == 1.0


def test_a_link_that_can_be_entered_is_a_folder_too(backend: _Backend) -> None:
    moves = _bash(backend, f'{_ANSWER}; {_MOVES}').content

    seen, result = _play(backend, _REPLY, 'cat answer', 'rm HERE', _SAYS_42, setup_script=moves)

    assert seen[0].content == '42' and result.score == 1.0


def test_in_the_tmp_of_a_sandbox_a_link_is_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr('tests.local_box.LocalBox', InTmp)
    backend, _ = local_box_backend(tmp_path, monkeypatch)

    with pytest.raises(PermissionError):
        _play(backend, _REPLY, _SAYS_42, setup_script=_bash(backend, _MOVES).content)

    assert _folder(backend).is_symlink()


@closed_to_us
def test_in_local_mode_a_closed_folder_is_none(local: LocalBackend) -> None:  # noqa: F811
    with pytest.raises(PermissionError):
        _play(local, _REPLY, _SAYS_42, setup_script='chmod 000 .')

    assert not _folder(local).stat().st_mode & 0o777
