"""An answer runs in a program of a session's check as in the check itself."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from deepgym import DeepGym, solution_runtime
from deepgym.models import Action, MultiTurnEnvironment
from deepgym.sandbox import own_verdict
from deepgym.session import LocalBackend, _guarded
from tests.test_failure_attribution import _skip_unless_it_loads_code, mode  # noqa: F401
from tests.test_local_reads import needs_sandbox

_ANSWER = """
import os, time

def reads(path):
    return os.access(path, os.R_OK)

def waits():
    time.sleep(60)
"""
_PROGRAM = """
import sys
from deepgym_solution import load_solution
answer = load_solution('answer.py')
try:
    print(answer.reads(sys.argv[1]), end=' ')
    answer.waits()
except TimeoutError as error:
    print(error)
"""
_CHECK = f"""
import json, os, subprocess, sys, tempfile
program = [sys.executable, '-c', {_PROGRAM!r}, tempfile.mkstemp()[1]]
own = {{'PYTHONPATH': os.pathsep.join(sys.path)}}
said = subprocess.run(program, env=own, stdout=subprocess.PIPE, text=True, check=True).stdout
print(json.dumps({{'score': 1.0, 'passed': True, 'details': said}}))
"""


@needs_sandbox
def test_an_answer_keeps_to_its_limits_in_a_program_of_the_check(mode: str) -> None:  # noqa: F811
    env = MultiTurnEnvironment(task='t', final_verifier_code=_CHECK, timeout_per_step=3)
    with DeepGym(mode=mode).session(env) as session:
        session.start()
        _skip_unless_it_loads_code(session, 'pass')
        session.step(Action(action_type='write_file', path='answer.py', content=_ANSWER))
        result = session.score()
    assert result.output.startswith('False solution call exceeded '), result


@pytest.fixture
def notes(tmp_path: Path) -> Path:
    """The folder of the check's own, as a sandbox's setup leaves it."""
    (notes := tmp_path / 'notes').mkdir()
    (notes / '.told').touch()
    (runtime := tmp_path / 'runtime').mkdir()
    (runtime / 'deepgym_solution.py').symlink_to(solution_runtime.__file__)
    (runtime / '.told').symlink_to(notes / '.told')
    return notes


def _said(notes: Path, check: str, *, first: bool = True) -> str:
    """What *check* prints last, as a session reads it. Only the *first* process of a run gets its
    limit so."""
    told = {
        'PATH': '/told',
        'DEEPGYM_ISOLATION': '{"kind": "none"}',
        'DEEPGYM_NOTES': str(notes),
        'DEEPGYM_RUNTIME': str(notes.with_name('runtime') / 'deepgym_solution.py'),
    } | ({'DEEPGYM_LIMIT': '60'} if first else {})
    program = [sys.executable, '-I', '-c', _guarded(check, 'mark')]
    done = subprocess.run(program, env=told, stdout=subprocess.PIPE, text=True)
    return own_verdict(done.stdout, 'mark').split()[-1]


def test_a_program_is_told_the_same_as_the_check(notes: Path) -> None:
    check = """
import deepgym_solution, json, os, subprocess, sys
program = 'import deepgym_solution, json; print(json.dumps(deepgym_solution._TOLD))'
own = {'PATH': '/nowhere', 'PYTHONPATH': os.pathsep.join(sys.path)}
said = subprocess.run([sys.executable, '-c', program], env=own, stdout=subprocess.PIPE).stdout
mark = {'DEEPGYM_CONSULTED': 'mark'}
print(json.loads(said) | mark == deepgym_solution._TOLD)
"""
    assert _said(notes, check) == 'True'


def test_a_check_has_the_runtimes_folder_first_on_its_path(notes: Path) -> None:
    assert _said(notes, 'import sys; print(sys.path[0])') == str(notes.with_name('runtime'))
    # That of its notes, which it may write, is nowhere on it.
    assert _said(notes, f'import sys; print({str(notes)!r} in sys.path)') == 'False'


@pytest.mark.skipif(os.geteuid() == 0, reason='root may write every folder')
def test_a_check_keeps_no_cache_of_the_runtime(notes: Path) -> None:
    """In a sandbox it may not write the runtime's folder, as here."""
    (runtime := notes.with_name('runtime')).chmod(0o555)
    try:
        assert _said(notes, 'import deepgym_solution; print("loaded")') == 'loaded'
        assert not [*notes.parent.rglob('__pycache__')]
    finally:
        runtime.chmod(0o755)


def test_only_the_first_process_of_a_check_writes_the_note(notes: Path) -> None:
    """The others may read it at any moment."""
    assert _said(notes, 'print("goes on")', first=False) == 'on'
    assert (notes / '.told').read_bytes() == b''


def test_the_note_is_there_before_the_agent_acts() -> None:
    """So a check can write it, or go on without, whatever the agent leaves of the disk."""
    backend = LocalBackend()
    try:
        assert backend._runtime.with_name('.told').read_bytes() == b''
    finally:
        backend.close()


@pytest.mark.skipif(not os.path.exists('/dev/full'), reason='needs a full disk')
def test_a_check_goes_on_where_the_disk_is_full(notes: Path) -> None:
    (notes / '.told').unlink()
    (notes / '.told').symlink_to('/dev/full')
    assert _said(notes, 'print("graded")') == 'graded'
