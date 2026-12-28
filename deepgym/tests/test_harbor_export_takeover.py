"""The step of an exported multi-turn task's tests/test.sh that takes the agent's folder over."""

import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from deepgym.harbor import export_environment
from deepgym.models import MultiTurnEnvironment
from tests.test_harbor_export import run_exported_parser

_TASK = MultiTurnEnvironment(name='task', task='t', final_verifier_code='raise SystemExit(1)')
"""A multi-turn task nothing here grades: only the takeover step of its test.sh runs."""


def _take_over(
    tmp_path: Path, workdir: Path, chown: str = '', limit: int = 30
) -> subprocess.CompletedProcess[str]:
    """Run the step of an exported tests/test.sh that takes the agent's folder over, with
    *workdir* standing in for /app and *limit* seconds to do it in.

    chown and chmod need root, so stand-ins write their arguments to calls.txt; *chown* is
    shell the first one runs before that.
    """
    test_sh = (export_environment(_TASK, tmp_path) / 'tests/test.sh').read_text()
    step = test_sh.split("<<'EOF'\n", 1)[1].split('\nEOF\n', 1)[0]
    tools, calls = tmp_path / 'tools', shlex.quote(str(tmp_path / 'calls.txt'))
    tools.mkdir()
    for name, first in (('chown', chown), ('chmod', '')):
        (tools / name).write_text(f'#!/bin/sh\n{first}\necho {name} "$@" >> {calls}\n')
        (tools / name).chmod(0o755)
    return subprocess.run(
        [sys.executable, '-I', '-', str(workdir), str(limit)],
        input=step,
        env={'PATH': f'{tools}{os.pathsep}/usr/bin{os.pathsep}/bin'},
        capture_output=True,
        text=True,
    )


def _judged_zero(tmp_path: Path, done: subprocess.CompletedProcess[str]) -> str:
    """The reason in the verdict that step printed in the verifier's place: the agent's 0,
    which the exported reward parser pays as reward 0."""
    assert done.returncode == 1
    verdict = json.loads(done.stdout)
    details = verdict.pop('details')
    assert verdict == {'score': 0.0, 'passed': False, 'error_type': 'policy_sandbox_failure'}
    assert done.stderr.strip() == details
    assert not (tmp_path / 'calls.txt').exists()  # the folder was not made root's: never graded
    code, logs = run_exported_parser(tmp_path / 'parser', done.stdout, done.returncode)
    assert code == 0 and json.loads((logs / 'reward.json').read_text()) == {'reward': 0.0}
    return details


def test_exported_multi_turn_test_script_drops_links_that_leave_the_work_directory(
    tmp_path: Path,
) -> None:
    workdir = tmp_path / 'app'
    (workdir / 'sub').mkdir(parents=True)
    (workdir / 'kept.txt').write_text('kept')
    (tmp_path / 'judge').mkdir()
    (tmp_path / 'judge' / 'expected.txt').write_text('secret')
    (workdir / 'sub' / 'inside').symlink_to('../kept.txt')
    (workdir / 'sub' / 'dangling').symlink_to('missing.txt')
    (workdir / 'sub' / 'absolute').symlink_to(tmp_path / 'judge' / 'expected.txt')
    (workdir / 'relative').symlink_to('../judge/expected.txt')
    (workdir / 'folder').symlink_to(tmp_path / 'judge')
    (workdir / 'not_there_yet').symlink_to('/opt/deepgym/judge/verifier.py')

    done = _take_over(tmp_path, workdir)

    assert (done.returncode, done.stdout) == (0, ''), done.stderr
    left = sorted(path.relative_to(workdir).as_posix() for path in workdir.rglob('*'))
    assert left == ['kept.txt', 'sub', 'sub/dangling', 'sub/inside']
    assert (workdir / 'sub' / 'inside').read_text() == 'kept'
    assert (tmp_path / 'judge' / 'expected.txt').read_text() == 'secret'
    # Then root owns every entry, and none keeps a special bit or lets others write.
    folder = workdir.resolve()
    assert (tmp_path / 'calls.txt').read_text().splitlines() == [
        f'chown -hR 0:0 {folder}',
        f'chmod -R a-st,go-w {folder}',
    ]


@pytest.mark.skipif(os.geteuid() == 0, reason='root can list any folder')
def test_exported_multi_turn_task_pays_zero_for_a_folder_it_cannot_list(tmp_path: Path) -> None:
    """A folder the step can't look into could hide a link out, so it is never graded: the
    agent made it so, and gets reward 0 with the reason."""
    hidden = tmp_path / 'app' / 'hidden'
    hidden.mkdir(parents=True)
    hidden.chmod(0o000)
    try:
        done = _take_over(tmp_path, tmp_path / 'app')
    finally:
        hidden.chmod(0o755)

    details = _judged_zero(tmp_path, done)
    assert 'has an entry that cannot be checked' in details and 'Permission denied' in details


MAKE_DEEP_TREE = """import os
folder = os.open('.', os.O_RDONLY)
for _ in range(30):
    os.mkdir('a' * 200, dir_fd=folder)
    folder = os.open('a' * 200, os.O_RDONLY, dir_fd=folder)
"""
"""Python that nests folders in the working one past the longest path a system takes: 30
names of 200 characters, where Linux stops at 4096 and macOS at 1024."""


def test_exported_multi_turn_task_pays_zero_for_a_path_too_long_to_check(tmp_path: Path) -> None:
    """Before, test.sh stopped at such a folder with no reward."""
    workdir = tmp_path / 'app'
    workdir.mkdir()
    subprocess.run([sys.executable, '-c', MAKE_DEEP_TREE], cwd=workdir, check=True)
    try:
        done = _take_over(tmp_path, workdir)
    finally:
        shutil.rmtree(workdir)

    details = _judged_zero(tmp_path, done)
    assert 'has an entry that cannot be checked' in details and 'File name too long' in details


@pytest.mark.skipif(sys.version_info >= (3, 12), reason='goes through any number of folders')
def test_exported_multi_turn_task_pays_zero_for_folders_nested_too_deep(tmp_path: Path) -> None:
    workdir = tmp_path / 'app'
    workdir.mkdir()
    nest = "import os\nfor _ in range(1200):\n    os.mkdir('a')\n    os.chdir('a')"
    subprocess.run([sys.executable, '-c', nest], cwd=workdir, check=True)
    try:
        done = _take_over(tmp_path, workdir)
    finally:
        subprocess.run(['rm', '-rf', workdir], check=True)  # which goes that deep

    assert 'has an entry that cannot be checked' in _judged_zero(tmp_path, done)


@pytest.mark.skipif(sys.version_info >= (3, 13), reason='follows any number of links')
def test_exported_multi_turn_task_pays_zero_for_too_many_links_in_a_row(tmp_path: Path) -> None:
    workdir = tmp_path / 'app'
    workdir.mkdir()
    for number in range(1200):
        (workdir / str(number)).symlink_to(str(number + 1))

    done = _take_over(tmp_path, workdir)

    assert 'has an entry that cannot be checked' in _judged_zero(tmp_path, done)


def test_exported_multi_turn_task_pays_zero_for_a_folder_too_large_to_check(tmp_path: Path) -> None:
    """The step has a time limit of its own, inside Harbor's: a folder with entries enough
    to outlast it would leave the run with no reward. Here a slow chown stands in for one."""
    workdir = tmp_path / 'app'
    workdir.mkdir()

    done = _take_over(tmp_path, workdir, chown='exec sleep 20', limit=1)

    assert f'{workdir.resolve()} is too large to check in 1s' == _judged_zero(tmp_path, done)


def test_exported_multi_turn_task_gets_no_reward_when_the_sandbox_refuses_the_chown(
    tmp_path: Path,
) -> None:
    """Not the agent's doing, so no verdict: the folder is not graded and nothing is paid."""
    workdir = tmp_path / 'app'
    workdir.mkdir()

    done = _take_over(tmp_path, workdir, chown='exit 1')

    assert done.returncode != 0 and done.stdout == ''
    assert 'CalledProcessError' in done.stderr
    code, logs = run_exported_parser(tmp_path / 'parser', done.stdout, done.returncode)
    assert code != 0 and not (logs / 'reward.json').exists()
