"""A gym's and a Harbor task's own files may not link outside their folder: what they lead
to would be read as the folder's own, such as a prompt, a verifier or a reference answer,
and so go into a sandbox or an export to Harbor. A link loop is a missing file, not a crash.
"""

import json
import re
import shutil
from pathlib import Path

import pytest

from deepgym.factory.scaffold import scaffold
from deepgym.harbor import HarborTask, export_environment
from deepgym.models import REFERENCE_FILES
from deepgym.registry import load_environment_dir
from tests.test_harbor import HELLO


def _gym(tmp_path: Path) -> Path:
    """A single-turn gym, ``env``, beside a file that is not its own: ``secret.txt``."""
    (tmp_path / 'secret.txt').write_text('host credentials\n', encoding='utf-8')
    return scaffold('env', 'function', tmp_path)


@pytest.mark.parametrize(
    'name', ['task.md', 'verifier.py', 'metadata.json', 'test_patch.diff', *REFERENCE_FILES]
)
def test_a_single_turn_file_linked_outside_the_gym_is_refused(tmp_path: Path, name: str) -> None:
    gym = _gym(tmp_path)
    (gym / name).unlink(missing_ok=True)
    (gym / name).symlink_to(tmp_path / 'secret.txt')

    with pytest.raises(ValueError, match=re.escape(f'{name} links outside env; copy the file in')):
        load_environment_dir(gym)


@pytest.mark.parametrize(
    'target',
    ['../secret.txt', 'hop', '../gone.txt', '..'],
    ids=['climbs out', 'link to a link', 'broken', 'folder'],
)
def test_a_link_out_is_refused_whatever_its_shape(tmp_path: Path, target: str) -> None:
    """``ln -s ../secret.txt task.md`` makes the first; ``hop`` is a link to ``secret.txt``."""
    gym = _gym(tmp_path)
    (gym / 'hop').symlink_to(tmp_path / 'secret.txt')
    (gym / 'task.md').unlink()
    (gym / 'task.md').symlink_to(target)

    with pytest.raises(ValueError, match=re.escape('task.md links outside env; copy the file in')):
        load_environment_dir(gym)


def test_a_single_turn_file_may_link_inside_the_gym(tmp_path: Path) -> None:
    gym = _gym(tmp_path)
    (gym / 'own').mkdir()
    names = ('task.md', 'verifier.py', 'reference_solution.py')
    for name in names:
        (gym / name).rename(gym / 'own' / name)
        (gym / name).symlink_to(Path('own', name))

    env = load_environment_dir(gym)

    own = [(gym / 'own' / name).read_text(encoding='utf-8') for name in names]
    assert [env.task, env.verifier_source, env.reference_solution] == own
    assert export_environment(env, tmp_path / 'out').is_dir()


def test_a_link_loop_in_a_gym_reads_as_a_missing_file(tmp_path: Path) -> None:
    """Python before 3.13 raises where it resolves a loop; the gym loads as if the file were
    not there, and is refused only for a file it needs."""
    gym = _gym(tmp_path)
    (gym / 'reference_solution.jq').symlink_to('reference_solution.jq')

    assert export_environment(load_environment_dir(gym), tmp_path / 'out').is_dir()
    (gym / 'task.md').unlink()
    (gym / 'task.md').symlink_to('task.md')
    with pytest.raises(ValueError, match='task.md not found'):
        load_environment_dir(gym)


def test_a_harbor_task_file_linked_outside_is_refused_as_a_gyms_is(tmp_path: Path) -> None:
    (tmp_path / 'secret.txt').write_text('host credentials\n', encoding='utf-8')
    task = shutil.copytree(HELLO, tmp_path / 'hello')
    (task / 'tests' / 'leak.txt').symlink_to(tmp_path / 'secret.txt')

    message = 'tests/leak.txt links outside hello; copy the file in'
    with pytest.raises(ValueError, match=re.escape(message)):
        HarborTask.from_dir(task)


def test_a_link_loop_in_a_harbor_task_makes_it_an_invalid_task(tmp_path: Path) -> None:
    task = shutil.copytree(HELLO, tmp_path / 'hello')
    (task / 'instruction.md').unlink()
    (task / 'instruction.md').symlink_to('instruction.md')

    with pytest.raises(ValueError, match='Invalid Harbor task'):
        HarborTask.from_dir(task)


def test_computer_use_checks_may_not_link_outside_the_folder_they_are_read_from(
    tmp_path: Path,
) -> None:
    """_checks.py, read from the folder that holds the gym, goes in front of its verifier."""
    gym = tmp_path / 'gyms' / 'env'
    gym.mkdir(parents=True)
    (gym / 'task.md').write_text('Sign up.', encoding='utf-8')
    (gym / 'verifier.py').write_text('print(1.0)', encoding='utf-8')
    (gym / 'metadata.json').write_text(json.dumps({'type': 'computer-use'}), encoding='utf-8')
    (tmp_path / 'secret.txt').write_text('host credentials\n', encoding='utf-8')
    checks = gym.parent / '_checks.py'
    checks.symlink_to(tmp_path / 'secret.txt')

    message = '_checks.py links outside gyms; copy the file in'
    with pytest.raises(ValueError, match=re.escape(message)):
        load_environment_dir(gym)
    checks.unlink()
    (gym.parent / 'lib').mkdir()
    (gym.parent / 'lib' / 'checks.py').write_text('CHECKS = 1\n', encoding='utf-8')
    checks.symlink_to(Path('lib', 'checks.py'))
    assert load_environment_dir(gym).final_verifier_code.startswith('CHECKS = 1\n')
