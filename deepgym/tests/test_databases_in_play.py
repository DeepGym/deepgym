"""A session's verifier that crashes over a SQLite database in the agent's folder gives the answer a
0, as over a file there. test_databases_without_a_verdict.py has the crashes that don't count."""

from __future__ import annotations

import os
import shlex
import sys
import tempfile
from pathlib import Path

import pytest

from deepgym import Action, DeepGym, MultiTurnEnvironment
from deepgym.models import RunResult
from deepgym.verifier_template import VerifierMode, render_verifier
from tests.test_what_an_answer_prints import _only_linux

_HEAD = """
import json, os, pathlib, sqlite3, subprocess, sys, tempfile, time
from multiprocessing import get_context
from unittest import mock
from urllib.parse import quote

file = pathlib.Path('app.db').absolute()

def rows(db):
    return db.execute('select count(*) from t').fetchone()[0]

"""
_JUDGES = "\nprint(json.dumps({'score': float(right), 'passed': right}))\n"
_OPENS = "sqlite3.connect('app.db')"
_ONE_ROW = f"""
db = {_OPENS}
db.execute('create table t(a)')
db.execute('insert into t values (1)')
db.commit()
"""
_A_0, _NO_VERDICT = (0.0, 'solution_error'), (None, 'runtime_error')
_not_as_root = pytest.mark.skipif(os.geteuid() == 0, reason='root may read and write everywhere')


def _score(
    dg: DeepGym,
    verifier: str,
    agent: str = _ONE_ROW,
    shape: VerifierMode = 'script',
    seconds: int = 30,
) -> RunResult:
    """What *verifier* makes of the work of an agent that runs the Python code *agent*."""
    code = f'import os, sqlite3, subprocess, sys\n{agent}'
    judge = render_verifier(_HEAD + verifier, shape)
    env = MultiTurnEnvironment(task='t', final_verifier_code=judge, timeout_per_step=seconds)
    with dg.session(env) as session:
        session.start()
        session.step(Action(action_type='write_file', path='work.py', content=code))
        # The same Python as the verifier's, as a newer one can bring a newer SQLite.
        session.step(Action(action_type='bash', content=f'{shlex.quote(sys.executable)} work.py'))
        return session.score()


def _verdict(result: RunResult) -> tuple[float | None, str | None]:
    """The score, or None if there is no verdict, and the error."""
    return result.score if result.has_verdict else None, result.error_type


@pytest.mark.parametrize(
    'opens',
    [
        _OPENS,
        "sqlite3.connect(b'app.db')",
        'sqlite3.connect(file)',
        "sqlite3.connect('file:app.db?mode=ro', uri=True)",
        "sqlite3.connect(f'{file.as_uri()}?mode=ro', uri=True)",
        "sqlite3.connect(f'file://localhost{quote(str(file))}', uri=True)",
    ],
)
def test_an_agent_that_left_no_database_gets_a_0(
    local_dg: DeepGym, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, opens: str
) -> None:
    (folder := tmp_path / 'two words').mkdir()  # The space is %20 in a URI.
    monkeypatch.setattr(tempfile, 'tempdir', str(folder))
    verifier = f'right = rows({opens}) == 1{_JUDGES}'
    assert _score(local_dg, verifier).score == 1.0
    assert _verdict(_score(local_dg, verifier, agent='')) == _A_0


_ANOTHER_TABLE = f"""
db = {_OPENS}
db.execute('pragma journal_mode=wal')
db.execute('create table other(a)')
"""
_IN_NEW_WORDS = f"""
{_ONE_ROW}
db.execute('pragma writable_schema=on')
db.execute("update sqlite_master set sql = 'create table t(a) in new words'")
db.commit()
db.close()
"""


@pytest.mark.parametrize(
    'agent',
    [
        "open('app.db', 'w').write('no database at all ' * 99)",
        "open('app.db', 'w')",
        "os.mkdir('app.db')",
        f"{_OPENS}.execute('create table other(a)'); os.chmod('.', 0o555)",
        _ANOTHER_TABLE,
        f"{_ANOTHER_TABLE}\nos.chmod('.', 0o555); os._exit(0)",
        _IN_NEW_WORDS,
    ],
    ids=[
        'no database',
        'an empty file',
        'a folder',
        'where nobody may write',
        'another table, in WAL mode',
        'another table, still open',
        'a table in words that no SQLite knows',
    ],
)
def test_so_does_one_that_left_something_else(local_dg: DeepGym, agent: str) -> None:
    result = _score(local_dg, f'right = rows({_OPENS}) == 1{_JUDGES}', agent)
    assert _verdict(result) == _A_0


_NO_ROWS = f"{_OPENS}.execute('select a from t where a > 1')"


@pytest.mark.parametrize(
    'crashes',
    [
        f'assert rows({_OPENS}) == 2',
        f'{_NO_ROWS}.fetchone()[0]',
        f'{_NO_ROWS}.fetchone().title()',
        f'{_NO_ROWS}.fetchall()[0]',
        f'next({_NO_ROWS})',
        f'[row] = {_NO_ROWS}',
        f'1 / len(list({_NO_ROWS}))',
        f"""
class DatabaseError(OSError): pass  # as that of pandas
try:
    try: {_OPENS}.execute('select b from t')
    except sqlite3.Error as error: raise DatabaseError('Execution failed') from error
except OSError as error: raise DatabaseError('No rows') from error""",
        f"""
try: {_NO_ROWS}.fetchone()[0]
except TypeError as error: raise error from error""",
    ],
    ids=[
        'AssertionError',
        'TypeError',
        'AttributeError',
        'IndexError',
        'StopIteration',
        'ValueError',
        'ZeroDivisionError',
        'of a library, by another',
        'from itself',
    ],
)
def test_any_error_over_what_is_in_it_counts(local_dg: DeepGym, crashes: str) -> None:
    assert _verdict(_score(local_dg, crashes)) == _A_0


@_only_linux  # On a Mac SQLite can't work in a fork.
@pytest.mark.parametrize(
    ('agent', 'verdict'),
    [
        ('', _A_0),
        pytest.param(f"{_ONE_ROW}\nos.chmod('app.db', 0)", _NO_VERDICT, marks=_not_as_root),
    ],
    ids=['no database', 'a private one'],
)
def test_so_does_one_in_a_fork(
    local_dg: DeepGym, agent: str, verdict: tuple[float | None, str]
) -> None:
    verifier = f"""
def count(_): return rows({_OPENS})
with get_context('fork').Pool(1) as pool: right = pool.map(count, [0]) == [1]
{_JUDGES}"""
    assert _score(local_dg, verifier).score == 1.0
    assert _verdict(_score(local_dg, verifier, agent)) == verdict


@pytest.mark.parametrize(
    'opens',
    [
        "sqlite3.connect(':memory:')",
        "sqlite3.connect('')",
        "sqlite3.connect('file::memory:?cache=shared', uri=True)",
        "sqlite3.connect('file:own?mode=memory&cache=shared', uri=True)",
        "sqlite3.connect(os.path.join(tempfile.mkdtemp(), 'own.db'))",
        "sqlite3.connect(f'file://localhost{quote(tempfile.mkdtemp())}/own.db', uri=True)",
    ],
)
def test_a_verifier_that_breaks_on_a_database_of_its_own_gives_no_verdict(
    local_dg: DeepGym, opens: str
) -> None:
    """Also after it has read the agent's."""
    result = _score(local_dg, f'rows({_OPENS}); right = rows({opens}) == 1{_JUDGES}')
    assert _verdict(result) == _NO_VERDICT


def test_a_lock_of_the_verifiers_stays(local_dg: DeepGym) -> None:
    """Closing a file ends all the locks that the process has there, so the guard opens it once."""
    verifier = f"""
(db := {_OPENS}).execute('begin exclusive')
{_OPENS}
asks = "import sqlite3; sqlite3.connect('app.db', timeout=0).execute('begin exclusive')"
right = subprocess.run([sys.executable, '-c', asks]).returncode == 1{_JUDGES}"""
    assert _score(local_dg, verifier).score == 1.0
