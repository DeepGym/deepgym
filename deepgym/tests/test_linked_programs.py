"""Many programs have a folder of their own below /usr/local, as Go and TeX Live do. On Linux an
answer sees one if a link in /usr/local/bin leads to it."""

import os
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from deepgym import judge, local_reads
from deepgym.core import DeepGym
from deepgym.factory.scaffold import scaffold
from deepgym.judge import local_isolation_kind
from deepgym.models import Environment
from deepgym.registry import load_environment_dir
from tests.test_local_reads import needs_sandbox, read_by

_RUNS = """
from deepgym_solution import run_solution


def verify(solution_path):
    done = run_solution(solution_path, allow_subprocess=True)
    return {'score': 0.5, 'details': done.stdout or done.stderr}
"""


@pytest.fixture
def local(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A folder that stands for /usr/local. It has a program that reads a file beside it, by the way
    that its users know: go is a link to a version."""
    folder = tmp_path.resolve() / 'local'
    parts = [folder / name for name in ('bin', 'lib', 'sbin')]
    for made in (folder / 'go-1.25/bin', *parts):
        made.mkdir(parents=True)
    (folder / 'go').symlink_to('go-1.25')
    (folder / 'go/VERSION').write_text('go 1.25\n')
    (folder / 'go/bin/go').write_text(f'#!/bin/sh\ncat {folder}/go/VERSION\n')
    (folder / 'go/bin/go').chmod(0o755)
    monkeypatch.setattr(local_reads, '_LOCAL', str(folder))
    for kind, system in local_reads._SYSTEM.items():
        monkeypatch.setitem(local_reads._SYSTEM, kind, (*system, *map(str, parts)))
    return folder


@pytest.mark.skipif(local_isolation_kind() != 'bwrap', reason='elsewhere it starts no program')
@pytest.mark.parametrize('linked', [True, False])
def test_an_answer_runs_a_program_that_has_a_link(
    local: Path, local_dg: DeepGym, linked: bool
) -> None:
    if linked:
        (local / 'bin/go').symlink_to(local / 'go/bin/go')
    answer = (
        'import subprocess\ntry:\n'
        f"    print(subprocess.run(['{local}/go/bin/go'], capture_output=True, text=True).stdout)\n"
        "except OSError:\n    print('none')\n"
    )
    env = Environment(task='t', verifier_code=_RUNS, verifier_mode='verify_function')

    result = local_dg.run(env, answer)

    assert result.output.strip() == ('go 1.25' if linked else 'none')


@needs_sandbox
def test_an_environment_in_that_folder_stays_hidden(local: Path, local_dg: DeepGym) -> None:
    """So does all that lies there: then the link leads to somebody's project."""
    (local / 'bin/go').symlink_to(local / 'go/bin/go')
    gym = scaffold('gym', 'function', local / 'go-1.25/envs')
    files = [gym / 'verifier.py', gym / 'reference_solution.py', local / 'go-1.25/VERSION']

    assert read_by(load_environment_dir(gym), files, local_dg) == []


@pytest.fixture
def shown(local: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., list[str]]:
    """What the sandbox shows of that folder, beside the parts that it always shows."""

    def look(*own: Path, kind: str = 'bwrap') -> list[str]:
        monkeypatch.setattr(judge, 'local_isolation_kind', lambda: kind)
        read = judge.local_isolation([], list(map(str, own)))['read']
        ours = [os.path.relpath(path, local) for path in read if Path(path).is_relative_to(local)]
        assert ours[:3] == ['bin', 'lib', 'sbin']
        return sorted(ours[3:])

    return look


def test_only_the_folder_of_the_program_is_shown(
    local: Path, shown: Callable[..., list[str]]
) -> None:
    for name in ('src/tool/bin/tool', 'src/app/app', 'other/bin/other', 'alone.sh', 'lib/npm.js'):
        (local / name).parent.mkdir(parents=True, exist_ok=True)
        (local / name).touch(mode=0o755)
    (local / 'other/notes.txt').touch(mode=0o644)
    assert shown() == []

    (local / 'bin/go').symlink_to(local / 'go/bin/go')
    (local / 'bin/tool').symlink_to('../src/tool/bin/tool')
    (local / 'sbin/alone').symlink_to('../alone.sh')
    (local / 'bin/npm').symlink_to('../lib/npm.js')  # in a folder that is shown anyway
    (local / 'bin/gone').symlink_to('../gone/bin/gone')
    (local / 'bin/notes').symlink_to('../other/notes.txt')  # no program
    (local / 'bin/all').symlink_to(local)
    (local / 'bin/elsewhere').symlink_to('/bin/sh')

    assert shown() == ['alone.sh', 'go', 'go-1.25', 'src/tool']
    assert shown(kind='macos') == []  # There an answer starts no program.


def test_each_link_to_a_folder_works(local: Path, shown: Callable[..., list[str]]) -> None:
    """They lead there in different ways, each through a link in a place that is not shown."""
    (local / 'other').symlink_to('go-1.25')
    (local / 'bin/go').symlink_to(local / 'go/bin/go')
    (local / 'bin/go-1.25').symlink_to(local / 'other/bin/go')

    assert shown() == ['go', 'go-1.25', 'other']


@pytest.mark.parametrize('whose', ['environment', 'home', 'Python', 'script', 'start', 'nobody'])
def test_what_is_somebodys_own_is_not_shown_by_a_link(
    local: Path, shown: Callable[..., list[str]], monkeypatch: pytest.MonkeyPatch, whose: str
) -> None:
    """Such as a link to a script of a project, or to the command of its virtual environment."""
    (local / 'go').unlink()
    (local / 'bin/go').symlink_to(local / 'go-1.25/bin/go')
    folder = local / 'go-1.25/app'
    folder.mkdir()
    for name, does in {
        'home': lambda: monkeypatch.setenv('HOME', str(folder)),
        'Python': lambda: monkeypatch.setattr(sys, 'prefix', str(folder)),
        'script': lambda: monkeypatch.setattr(sys, 'path', [str(folder), *sys.path[1:]]),
        'start': lambda: monkeypatch.chdir(folder),
    }.items():
        if name == whose:
            does()

    own = [folder] if whose == 'environment' else []
    assert shown(*own) == (['go-1.25'] if whose == 'nobody' else [])


def test_a_start_folder_that_is_gone_ends_no_run(
    local: Path, shown: Callable[..., list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    (local / 'bin/go').symlink_to(local / 'go/bin/go')
    (local / 'gone').mkdir()
    monkeypatch.chdir(local / 'gone')
    (local / 'gone').rmdir()

    assert shown() == ['go', 'go-1.25']
