"""An environment's files go only where its run keeps them: starting files in the session's work
directory, by the path rules of the system the sandbox runs, and support files beside the
verifier, even when an environment changed after it was made."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from deepgym import ComputerUseEnvironment, DeepGym, Environment, MultiTurnEnvironment
from deepgym.api.schemas import CreateSessionRequest

REFUSED = [
    *('/notes.txt', '../notes.txt', 'data/../../notes.txt', 'data/../notes.txt'),
    *('..', '.', '', 'notes\0.txt'),
]
"""Refused on every system: absolute, with a ``..`` part, or naming no file."""

REFUSED_ON_WINDOWS = [
    'C:\\notes.txt',
    'C:notes.txt',
    '\\notes.txt',
    '\\\\server\\share\\notes.txt',
    '..\\notes.txt',
    'data\\..\\notes.txt',
]
"""On Linux a backslash and a colon are characters of a file's name, so these stay inside."""

INSIDE = ['in.txt', './notes.txt', 'data/in.txt', '..data/v1..2.txt', '.config/app.ini']


def _windows(paths: list[str]) -> ComputerUseEnvironment:
    return ComputerUseEnvironment(
        task='t', os='windows', snapshot='app', files=dict.fromkeys(paths, 'x')
    )


@pytest.mark.parametrize('model', [MultiTurnEnvironment, ComputerUseEnvironment])
@pytest.mark.parametrize('path', REFUSED)
def test_a_starting_file_outside_the_work_directory_is_refused(
    model: type[MultiTurnEnvironment], path: str
) -> None:
    with pytest.raises(ValidationError, match='starting file .* must be a relative path'):
        model(task='t', files={'in.txt': 'x', path: 'x'})


@pytest.mark.parametrize('path', [*REFUSED, *REFUSED_ON_WINDOWS])
def test_a_windows_desktop_reads_the_paths_as_windows_does(path: str) -> None:
    with pytest.raises(ValidationError, match='starting file .* must be a relative path'):
        _windows(['in.txt', path])


def test_paths_inside_the_work_directory_are_kept_as_written() -> None:
    linux = [*INSIDE, *REFUSED_ON_WINDOWS]
    windows = [*INSIDE, 'data\\in.txt']

    assert list(MultiTurnEnvironment(task='t', files=dict.fromkeys(linux, 'x')).files) == linux
    assert list(_windows(windows).files) == windows


@pytest.mark.parametrize('environment_type', ['multi-turn', 'computer-use'])
def test_the_api_refuses_an_inline_environment_with_such_a_file(environment_type: str) -> None:
    spec = {'task': 't', 'type': environment_type, 'files': {'../notes.txt': 'x'}}

    with pytest.raises(ValidationError, match='starting file'):
        CreateSessionRequest.model_validate({'environment': spec})


def test_a_local_session_writes_starting_files_in_its_work_directory(local_dg: DeepGym) -> None:
    env = MultiTurnEnvironment(
        task='t', files=dict.fromkeys(INSIDE, 'x'), setup_script='find . -type f | sort'
    )
    with local_dg.session(env) as session:
        written = session.start().content.split()

    assert written == sorted(f'./{path.removeprefix("./")}' for path in INSIDE)


@pytest.mark.parametrize('outside', ['../notes.txt', '{folder}/notes.txt'])
def test_a_local_session_refuses_a_file_path_changed_after_the_environment_was_made(
    local_dg: DeepGym, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outside: str
) -> None:
    monkeypatch.setattr('tempfile.tempdir', str(tmp_path))  # the work directory's own parent
    env = MultiTurnEnvironment(task='t', files={'notes.txt': 'x'}, setup_script='touch ran.txt')
    changed = env.model_copy(update={'files': {outside.format(folder=tmp_path): 'x'}})

    with local_dg.session(changed) as session:
        with pytest.raises(ValueError, match='starting file .* must be a relative path'):
            session.start()
        assert not list(tmp_path.rglob('*.txt'))


def test_a_local_run_refuses_a_support_file_changed_after_the_environment_was_made(
    local_dg: DeepGym, tmp_path: Path
) -> None:
    env = Environment(task='t', verifier_code='return 1.0')
    changed = env.model_copy(update={'support_files': {f'{tmp_path}/notes.txt': 'x'}})

    with pytest.raises(ValueError, match='support file .* must be a relative path'):
        local_dg.run(changed, '')
    assert not list(tmp_path.rglob('*.txt'))
