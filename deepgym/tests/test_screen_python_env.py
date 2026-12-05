"""`deepgym screen` runs an environment a Python file of the caller's own defines, outside
the repo and registered nowhere: ``FILE.py:NAME``.

The real SDK answers over an in-memory transport: no provider is called and no key is read.
"""

import json
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from deepgym.cli import main
from deepgym.models import Environment, MultiTurnEnvironment
from deepgym.screen_tasks import resolve_screen_tasks
from tests.sdk_stubs import install, openai_sse
from tests.test_screen_cli_spend import RATES

HELPER = 'zz_private_env_helpers'
ADD_TASK = 'Write a function `add(a, b)` that returns the sum of two numbers.'
ENVS = f"""
from pathlib import Path

from deepgym import Environment, MultiTurnEnvironment
from {HELPER} import ADD_TASK  # a module beside this file

with Path(__file__).with_name('runs.txt').open('a') as runs:
    runs.write('ran\\n')

if __name__ == '__main__':
    raise RuntimeError('a screen runs this file, but not as __main__')

ADD = Environment(
    task=ADD_TASK,
    verifier_code=(
        'from deepgym_solution import load_solution\\n'
        'sol = load_solution(solution_path)\\n'
        'return 1.0 if sol.add(2, 3) == 5 else 0.0\\n'
    ),
)
SESSION = MultiTurnEnvironment(task='Fix it.', max_steps=3)
COUNT = 3
"""


@pytest.fixture()
def envs(tmp_path: Path) -> Path:
    """A Python file of private environments, which imports a module beside it."""
    path = tmp_path / 'private' / 'envs.py'
    path.parent.mkdir()
    path.write_text(ENVS, encoding='utf-8')
    path.with_name(f'{HELPER}.py').write_text(f'ADD_TASK = {ADD_TASK!r}\n')
    return path


def test_a_python_file_names_an_environment_to_screen(
    envs: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    decoy = tmp_path / 'elsewhere'  # a module of the same name, already on the import path
    decoy.mkdir()
    (decoy / f'{HELPER}.py').write_text("ADD_TASK = 'a task from elsewhere'\n")
    monkeypatch.syspath_prepend(str(decoy))
    monkeypatch.setenv('HOME', str(tmp_path))

    typed = ['~/private/envs.py:ADD', f'{envs.parent}/../private/envs.py:SESSION']
    tasks = resolve_screen_tasks(typed)

    add, session = f'{envs.resolve()}:ADD', f'{envs.resolve()}:SESSION'
    assert list(tasks) == [add, session]  # the file as it resolves, not as typed
    assert (envs.parent / 'runs.txt').read_text() == 'ran\n'  # one run for both names
    assert isinstance(tasks[add], Environment)
    assert tasks[add].task == ADD_TASK  # the file's folder came first on the import path
    assert str(envs.parent) not in sys.path and HELPER not in sys.modules  # and left no trace
    # A screen gives a session no step limit, as it does a registered one.
    assert isinstance(tasks[session], MultiTurnEnvironment) and tasks[session].max_steps is None
    with pytest.raises(ValueError, match='Duplicate'):
        resolve_screen_tasks([f'{envs}:ADD', f'{envs.parent}/../private/envs.py:ADD'])
    with pytest.raises(ValueError, match="defines no environment named 'COUNT'"):
        resolve_screen_tasks([f'{envs}:COUNT'])
    with pytest.raises(ValueError, match="defines no environment named 'MISSING'"):
        resolve_screen_tasks([f'{envs}:MISSING'])


def test_screen_runs_a_private_environment_with_its_attempts_spend_limit_and_traces(
    envs: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('DEEPGYM_TRACES_DIR', str(tmp_path / 'traces'))
    Path('prices.json').write_text(json.dumps({'fake-model': RATES}))
    install(monkeypatch, 'openai', 200, openai_sse('def add(a, b):\n    return a + b\n'))
    task = f'{envs.resolve()}:ADD'
    command = ['deepgym', 'screen', task, '--mode', 'local', '--allow-local-exec']
    options = ['--attempts', '3', '--concurrency', '2', '--prices', 'prices.json']
    monkeypatch.setattr(
        sys, 'argv', [*command, '--model', 'fake-model', *options, '--max-spend', '1']
    )

    main()

    lines = Path('screen.jsonl').read_text().splitlines()
    header, row, summary = (json.loads(line) for line in lines)
    assert list(header['tasks']) == [task]
    assert (header['concurrency'], header['max_spend_usd']) == (2, 1.0)
    assert (row['task_id'], row['valid'], row['pass_rate']) == (task, 3, 1)
    assert (summary['attempts'], summary['not_run']) == (3, 0)
    assert len(list((tmp_path / 'traces').rglob('*.jsonl'))) == 3


def _module(here: Path, source: str) -> None:
    (here / f'{HELPER}.py').write_text(source)


def _module_linked_from_outside(here: Path, source: str) -> None:
    outside = here.parent / f'lib_{here.name}.py'
    outside.write_text(source)
    (here / f'{HELPER}.py').symlink_to(outside)


def _package(here: Path, source: str) -> None:
    (here / HELPER).mkdir()
    (here / HELPER / '__init__.py').write_text('from .tasks import ADD_TASK\n')
    (here / HELPER / 'tasks.py').write_text(source)


@pytest.mark.parametrize(
    'neighbour',
    [_module, _module_linked_from_outside, _package],
    ids=['module', 'link out of the folder', 'package'],
)
def test_each_file_imports_its_own_neighbours(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, neighbour: Callable[[Path, str], None]
) -> None:
    """Two files whose neighbours share a name, as two ``python FILE.py`` runs of their own
    would import them; a module they import from elsewhere stays loaded."""
    shared = tmp_path / 'shared'
    shared.mkdir()
    (shared / 'zz_shared_env_lib.py').write_text('')
    monkeypatch.syspath_prepend(str(shared))
    monkeypatch.delitem(sys.modules, 'zz_shared_env_lib', raising=False)
    targets = []
    for folder in ('a', 'b'):
        here = tmp_path / folder
        here.mkdir()
        neighbour(here, f"ADD_TASK = 'the task of {folder}'\n")
        (here / 'envs.py').write_text(
            'import zz_shared_env_lib\n'
            f'from deepgym import MultiTurnEnvironment\nfrom {HELPER} import ADD_TASK\n'
            'T = MultiTurnEnvironment(task=ADD_TASK)\n'
        )
        targets.append(f'{here / "envs.py"}:T')

    tasks = resolve_screen_tasks(targets)

    assert [env.task for env in tasks.values()] == ['the task of a', 'the task of b']
    assert 'zz_shared_env_lib' in sys.modules


def test_a_library_kept_in_the_files_folder_is_imported_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A virtual environment inside the files' folder, as ``uv init`` lays a project out,
    holds no neighbours: the screen keeps its libraries, so two files share one import."""
    project = tmp_path / 'project'
    site = project / '.venv' / 'lib' / 'python3' / 'site-packages'
    site.mkdir(parents=True)
    (site / 'zz_venv_env_lib.py').write_text(
        'from pathlib import Path\n'
        "with Path(__file__).with_name('imports.txt').open('a') as imports:\n"
        "    imports.write('imported\\n')\n"
    )
    monkeypatch.syspath_prepend(str(site))
    monkeypatch.delitem(sys.modules, 'zz_venv_env_lib', raising=False)
    for file, name in (('envs.py', 'T'), ('more_envs.py', 'U')):
        (project / file).write_text(
            'import zz_venv_env_lib\nfrom deepgym import MultiTurnEnvironment\n'
            f'{name} = MultiTurnEnvironment(task="t")\n'
        )

    resolve_screen_tasks([f'{project}/envs.py:T', f'{project}/more_envs.py:U'])

    assert (site / 'imports.txt').read_text() == 'imported\n'


def test_a_task_folder_whose_path_holds_a_colon_is_still_a_folder(tmp_path: Path) -> None:
    folder = tmp_path / 'tasks:2026' / 'add'
    folder.mkdir(parents=True)
    (folder / 'task.md').write_text('Submit one integer.')
    (folder / 'verifier.py').write_text('return 1.0')

    assert list(resolve_screen_tasks([str(folder)])) == [str(folder.resolve())]
