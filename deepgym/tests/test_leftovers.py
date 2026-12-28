"""What an answer leaves behind is deleted, and costs neither its own verdict nor another one."""

from __future__ import annotations

import os
import shlex
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

import deepgym.judge
from deepgym import DeepGym
from deepgym.leftovers import delete_folder
from deepgym.models import Action, Environment, MultiTurnEnvironment, RunResult

ANSWER = """
import os

here = os.getcwd()
for _ in range(40):
    os.mkdir('d')
    os.chdir('d')
os.chdir(here)
says = {says}
print(says)
"""
STARTS_IT = """
import json, sys
from deepgym_solution import run_solution

right = run_solution((sys.argv[1:] or ['answer.py'])[0]).stdout == '42\\n'
print(json.dumps({'score': float(right), 'passed': right}))
"""
LOADS_IT = """
import json, sys
from deepgym_solution import load_solution

right = load_solution((sys.argv[1:] or ['answer.py'])[0]).says == 42
print(json.dumps({'score': float(right), 'passed': right}))
"""


@pytest.fixture
def rmtree_gives_up(monkeypatch: pytest.MonkeyPatch) -> None:
    """shutil.rmtree as in some Pythons, but it gives up after 20 levels already."""
    real = shutil.rmtree

    def rmtree(path: str, *args: object, **kwargs: object) -> None:
        if any(here.count('/d') - str(path).count('/d') > 20 for here, *_ in os.walk(path)):
            raise RecursionError('maximum recursion depth exceeded')
        real(path, *args, **kwargs)

    monkeypatch.setattr(shutil, 'rmtree', rmtree)


def _deep(folder: Path, levels: int, name: str = 'd') -> Path:
    """Make *folder* with so many levels in it, step by step, as no path may be that long."""
    folder.mkdir()
    at = os.open(folder, os.O_RDONLY)
    for _ in range(levels):
        os.mkdir(name, dir_fd=at)
        inner = os.open(name, os.O_RDONLY, dir_fd=at)
        os.close(at)
        at = inner
    os.close(at)
    return folder


def _run(verifier: str, answer: str) -> RunResult:
    env = Environment(task='t', verifier_code=verifier, verifier_mode='script')
    return DeepGym(mode='local').run(env, answer)


def _session(verifier: str, answer: str) -> RunResult:
    env = MultiTurnEnvironment(task='t', final_verifier_code=verifier)
    with DeepGym(mode='local').session(env) as session:
        session.start()
        session.step(Action(action_type='write_file', path='answer.py', content=answer))
        session.step(Action(action_type='bash', content=f'{shlex.quote(sys.executable)} answer.py'))
        return session.score()


@pytest.mark.usefixtures('rmtree_gives_up')
@pytest.mark.parametrize('verifier', [STARTS_IT, LOADS_IT], ids=['started', 'loaded'])
@pytest.mark.parametrize('grade', [_run, _session])
def test_an_answer_that_leaves_deep_folders_gets_its_score(
    grade, verifier: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs = Path(deepgym.judge.local_runs_root())
    before = set(runs.iterdir())
    monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path))

    results = [grade(verifier, ANSWER.format(says=says)) for says in (42, 41, 42)]

    assert [(result.score, result.error_type) for result in results] == [
        (1.0, None),
        (0.0, None),
        (1.0, None),
    ]
    assert set(runs.iterdir()) == before
    assert not list(tmp_path.iterdir())


@pytest.mark.usefixtures('rmtree_gives_up')
@pytest.mark.parametrize('clean_up', ['_remove_stale_roots', '_remove_runs_root'])
@pytest.mark.parametrize('deleted', [True, False])
def test_what_is_left_of_a_program_fails_neither_its_end_nor_a_later_one(
    deleted: bool, clean_up: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path))
    left = _deep(tmp_path / 'deepgym_runs_dead', 40)
    (left / '.owner.lock').touch()
    monkeypatch.setattr(deepgym.judge, '_runs_root', [left])
    if not deleted:
        monkeypatch.setenv('PATH', '')  # so there is no rm

    getattr(deepgym.judge, clean_up)()

    assert left.exists() is not deleted


def test_only_the_folder_goes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Whatever it is called, whatever is closed in it and wherever the links in it lead."""
    kept = tmp_path / 'kept'
    kept.mkdir()
    (kept / 'file').touch(0o400)
    before = [path.stat().st_mode for path in (kept, kept / 'file')]
    monkeypatch.chdir(tmp_path)
    folder, link, file = _deep(Path('-i'), 40), Path('link'), Path('file')
    link.symlink_to(kept)
    os.link(kept / 'file', file)
    _deep(folder / 'out of reach', 25, 'n' * 200)
    for name in ('-rf', '--', '..\n', 'd/-rf'):
        (folder / name).symlink_to(kept)
    for name, mode in {'unwritable': 0o500, 'closed': 0, 'd/' * 40 + 'closed': 0}.items():
        inner = folder / name / 'inner'
        inner.mkdir(parents=True)
        for closed in (inner, folder / name):
            os.link(kept / 'file', closed / 'file')
            closed.chmod(mode)
    folder.chmod(0o500)

    for left in (folder, link, file):
        delete_folder(left)

    assert [path.name for path in tmp_path.iterdir()] == ['kept']
    assert [path.stat().st_mode for path in (kept, kept / 'file')] == before


def test_a_thousand_levels_go(tmp_path: Path) -> None:
    folder = _deep(tmp_path / 'deep', 1000)

    delete_folder(folder)

    assert not folder.exists()


def test_an_ordinary_folder_needs_no_other_program(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = _deep(tmp_path / 'ordinary', 5)
    (folder / 'to_itself').symlink_to('.')
    monkeypatch.setenv('PATH', '')

    delete_folder(folder)

    assert not folder.exists()


@pytest.mark.parametrize('name', ['d', 'd' * 200], ids=['short', 'too long for one path'])
def test_other_answers_can_still_open_files_meanwhile(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder, real, opened = _deep(tmp_path / 'deep', 200, name), os.open, []

    def counted(*args: object, **kwargs: object) -> int:
        opened.append(real(*args, **kwargs))
        return opened[-1]

    monkeypatch.setattr(os, 'open', counted)
    os.close(os.open(os.devnull, os.O_RDONLY))

    delete_folder(folder)

    assert not folder.exists()
    assert max(opened) < opened[0] + 50
