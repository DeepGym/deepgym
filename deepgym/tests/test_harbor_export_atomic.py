"""An export writes each task inside a hidden folder and moves it into place in one step:
what a stopped, a racing or a refused export leaves, and DeepGym's task listings around it."""

import errno
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from deepgym.exceptions import DeepGymError
from deepgym.harbor import HarborTask, export_environment, task_dirs
from deepgym.registry import load_environment
from deepgym.screen_tasks import resolve_screen_tasks
from tests.conftest import TWO_SUM_DIR
from tests.console_client import make_client
from tests.test_harbor import _cli

STAGING = '.deepgym-export-'
"""How the name of the hidden folder an export writes its task in starts."""

_KILLED_IN_TEST_SH = """
import os, signal, sys
from pathlib import Path
from deepgym.harbor import export_environment
from deepgym.registry import load_environment_dir

write_text = Path.write_text

def dying(path, data, *args, **kwargs):
    if path.parts[-2:] == ('tests', 'test.sh'):
        write_text(path, data[: len(data) // 2], *args, **kwargs)
        os.kill(os.getpid(), signal.SIGKILL)
    return write_text(path, data, *args, **kwargs)

Path.write_text = dying
export_environment(load_environment_dir(Path(sys.argv[1])), Path(sys.argv[2]))
"""
"""Export one gym folder and die, as from SIGKILL, halfway through writing tests/test.sh."""


class _StoppedError(Exception):
    """An export stopped part way: the file it had just written, and what its folder held."""


@pytest.mark.parametrize('stop', [_StoppedError, KeyboardInterrupt], ids=['an error', 'Ctrl-C'])
def test_an_export_stopped_part_way_leaves_no_task_and_can_run_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stop: type[BaseException]
) -> None:
    """Harbor runs each folder with a task.toml in it; a stop just after task.toml is
    written, by an error or by Ctrl-C, must leave none, half written, and nothing in the
    next export's way."""
    env, out = load_environment('two_sum'), tmp_path / 'tasks'
    write_text = Path.write_text

    def stop_after_task_toml(path: Path, *args: object, **kwargs: object) -> int:
        written = write_text(path, *args, **kwargs)
        if path.name == 'task.toml':
            raise stop(path, list(out.iterdir()))
        return written

    with monkeypatch.context() as patch:
        patch.setattr(Path, 'write_text', stop_after_task_toml)
        with pytest.raises(stop) as stopped:
            export_environment(env, out)

    # Written in one hidden folder inside *out*, so moving it into place is a rename.
    written, held = stopped.value.args
    assert len(held) == 1 and held[0].name.startswith(STAGING)
    assert written.is_relative_to(held[0]) and not (held[0] / 'task.toml').exists()
    assert list(out.iterdir()) == []
    folder = export_environment(env, out)
    assert list(out.iterdir()) == [folder]
    assert HarborTask.from_dir(folder).solution
    assert folder.stat().st_mode == (folder / 'tests').stat().st_mode


@pytest.mark.usefixtures('registry_cache')
def test_a_killed_export_is_in_no_task_listing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A kill leaves the hidden folder, with a task.toml one level down. Import, screen and
    the console's task set import list only whole tasks: none until the export runs again,
    then the one it writes."""
    out = tmp_path / 'tasks'
    command = [sys.executable, '-c', _KILLED_IN_TEST_SH, TWO_SUM_DIR, out]
    killed = subprocess.run(command, capture_output=True, check=False)
    assert killed.returncode == -signal.SIGKILL, killed.stderr
    [staging] = out.iterdir()
    assert staging.name.startswith('.') and (staging / 'two_sum' / 'task.toml').is_file()

    assert task_dirs(out) == []
    with pytest.raises(ValueError, match='No screen tasks'):
        resolve_screen_tasks([str(out)])

    whole = [str(export_environment(load_environment('two_sum'), out).resolve())]
    assert _cli('harbor', 'import', str(out)) == 0
    assert '1 of 1 tasks parsed' in capsys.readouterr().out
    assert list(resolve_screen_tasks([str(out)])) == whole
    assert list(resolve_screen_tasks(harbor=str(out))) == whole
    with make_client(tmp_path) as client:
        response = client.post('/api/tasksets/harbor-import', json={'path': str(out), 'name': 'fx'})
    assert response.status_code == 201, response.text
    assert response.json()['taskset']['environments'] == ['fx/two_sum']
    assert response.json()['invalid'] == []


def test_a_task_set_inside_a_hidden_folder_is_still_listed(tmp_path: Path) -> None:
    """As a dataset cloned into ~/.deepgym is: only hidden folders below the root are skipped."""
    out = tmp_path / '.deepgym' / 'tasks'
    folder = export_environment(load_environment('two_sum'), out)
    assert task_dirs(out) == [folder]
    assert list(resolve_screen_tasks([str(out)])) == [str(folder.resolve())]


def test_of_two_exports_at_once_the_one_that_moves_second_gets_the_usual_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both find no task folder and write their own; the first to move it into place wins,
    and the other says the folder exists rather than what the move said."""
    env, out = load_environment('two_sum'), tmp_path / 'tasks'
    rename = Path.rename
    first: list[Path] = []

    def other_export_moves_first(path: Path, target: Path) -> Path:
        monkeypatch.setattr(Path, 'rename', rename)
        first.append(export_environment(env, out))
        return rename(path, target)

    monkeypatch.setattr(Path, 'rename', other_export_moves_first)
    with pytest.raises(DeepGymError, match='two_sum already exists; remove it to export again'):
        export_environment(env, out)

    assert first == [out / 'two_sum'] and list(out.iterdir()) == first
    assert HarborTask.from_dir(first[0]).solution


def test_a_broken_link_in_the_task_folders_place_is_refused_before_anything_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env, out = load_environment('two_sum'), tmp_path / 'tasks'
    out.mkdir()
    (out / 'two_sum').symlink_to(tmp_path / 'nowhere')

    def staged(*args: object, **kwargs: object) -> str:
        raise AssertionError('the export made its hidden folder before it looked')

    monkeypatch.setattr(tempfile, 'mkdtemp', staged)
    with pytest.raises(DeepGymError, match='two_sum already exists; remove it to export again'):
        export_environment(env, out)
    assert list(out.iterdir()) == [out / 'two_sum'] and (out / 'two_sum').is_symlink()


def test_a_failed_move_with_nothing_in_the_way_keeps_its_own_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / 'tasks'

    def denied(path: Path, target: Path) -> Path:
        raise PermissionError(errno.EACCES, 'Permission denied', str(target))

    monkeypatch.setattr(Path, 'rename', denied)
    with pytest.raises(PermissionError, match='Permission denied'):
        export_environment(load_environment('two_sum'), out)
    assert list(out.iterdir()) == []


def test_a_task_name_as_long_as_a_file_name_can_be_exports(tmp_path: Path) -> None:
    longest = os.pathconf(tmp_path, 'PC_NAME_MAX')
    env = load_environment('two_sum').model_copy(update={'name': 'x' * longest})
    folder = export_environment(env, tmp_path / 'tasks')
    assert folder.name == env.name and HarborTask.from_dir(folder).solution
