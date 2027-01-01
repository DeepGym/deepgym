"""A session's verifier that opened a SQLite database in the agent's folder can fail though the work
is right: it can't read the database, as another user than the agent or with another SQLite, or
something else is missing. That gives no verdict."""

from __future__ import annotations

import pytest

from deepgym import DeepGym
from deepgym.exceptions import VerifierError
from tests.test_databases_in_play import (
    _IN_NEW_WORDS,
    _JUDGES,
    _NO_VERDICT,
    _ONE_ROW,
    _OPENS,
    _not_as_root,
    _score,
    _verdict,
)
from tests.test_what_an_answer_prints import _only_linux

_IN_WAL_MODE = "db.execute('pragma journal_mode=wal'); db.close()"
_STILL_OPEN = "db.execute('pragma journal_mode=wal'); db.execute('create table other(a)')"
# It stays in memory until the cache is full.
_HALF_A_CHANGE = """
db.execute('pragma cache_size=5')
db.execute('pragma cache_spill=5')
db.execute('insert into t values (zeroblob(500000))')
"""
_NO_MORE_FILES = "os.chmod('data', 0o555)"


@_not_as_root
@pytest.mark.parametrize(
    ('then', 'closes'),
    [
        ('', "os.chmod('data/app.db', 0)"),
        ('', "os.chmod('data', 0)"),
        (_HALF_A_CHANGE, "os.chmod('data/app.db', 0o444)"),
        (_HALF_A_CHANGE, "os.chmod('data/app.db-journal', 0o444)"),
        (_IN_WAL_MODE, _NO_MORE_FILES),
        (f"{_IN_WAL_MODE}; os.symlink('data/app.db', 'app.db')", _NO_MORE_FILES),
        (f"{_STILL_OPEN}; os.remove('data/app.db-shm')", _NO_MORE_FILES),
        (_STILL_OPEN, "os.chmod('data/app.db-wal', 0)"),
    ],
    ids=[
        'the file',
        'its folder',
        'in the middle of a change',
        'only the record of the change',
        'in WAL mode',
        'in WAL mode, by a link',
        'in WAL mode, without its index',
        'in WAL mode, only the log',
    ],
)
def test_one_that_only_the_verifier_may_not_read_gives_no_verdict(
    local_dg: DeepGym, then: str, closes: str
) -> None:
    """In a sandbox it is another user than the agent. To read most of these, SQLite has to write.
    What else the verifier opens, before or after, changes nothing."""
    work = f"os.mkdir('data')\n{_ONE_ROW.replace('app.db', 'data/app.db')}\n{then}"
    opens = 'sqlite3.connect(file)' if 'symlink' in then else "sqlite3.connect('data/app.db')"
    verifier = f'{_OPENS}; db = {opens}; {_OPENS}; right = rows(db) == 1{_JUDGES}'
    assert _score(local_dg, verifier, f'{work}\nos._exit(0)').score == 1.0
    result = _score(local_dg, verifier, f'{work}\n{closes}\nos._exit(0)')
    assert _verdict(result) == _NO_VERDICT


_BY_A_FORK = "get_context('fork').Pool(1).map(look, [0])[0]"


@_not_as_root
@pytest.mark.parametrize('first', ['', "open('app.db', 'w')"], ids=['missing', 'empty'])
@pytest.mark.parametrize('found', ['look(0)', pytest.param(_BY_A_FORK, marks=_only_linux)])
def test_so_does_one_that_comes_late(local_dg: DeepGym, found: str, first: str) -> None:
    verifier = f"""
def look(_):
    name = 'file:app.db?mode=ro'
    try: rows(sqlite3.connect(name, uri=True))
    except sqlite3.Error: os.rename('late.db', 'app.db')
    return rows(sqlite3.connect(name, uri=True))
right = {found} == 1{_JUDGES}"""
    work = _ONE_ROW.replace('app.db', 'late.db') + first
    assert _score(local_dg, verifier, work).score == 1.0
    result = _score(local_dg, verifier, f"{work}\nos.chmod('late.db', 0)")
    assert _verdict(result) == _NO_VERDICT


_IN_THE_LOG = f"""
db = {_OPENS}
db.execute('pragma journal_mode=wal')
{_ONE_ROW}
os._exit(0)"""
_LOCKED = f"""
{_ONE_ROW}
locks = '''
import sqlite3, time
db = sqlite3.connect('app.db')
db.execute('begin exclusive')
print('locked', flush=True)
time.sleep(20)
'''
said, rest = subprocess.PIPE, subprocess.DEVNULL
holds = subprocess.Popen([sys.executable, '-c', locks], stdin=rest, stdout=said, stderr=rest)
holds.stdout.readline()
"""
_WITH_AN_OWN = f"""
db = {_OPENS}
db.create_collation('own', lambda a, b: (a > b) - (a < b))
db.create_function('own', 0, lambda: 1, deterministic=True)
db.executescript('''{{}}''')
db.commit()
"""
_A_COLUMN = """create table work(a, b as (own()));
create view t as select b from work where b > 0"""
_A_MODULE = """
db.execute('pragma writable_schema=on')
db.execute("update sqlite_master set sql = 'create virtual table t using own(a)' where name = 't'")
db.commit()
"""
_BY_A_NEWER_SQLITE = f"""
{_IN_NEW_WORDS}
major, minor, last = sqlite3.sqlite_version_info
with open('app.db', 'r+b') as file:
    file.seek(96)
    file.write((major * 1_000_000 + minor * 1_000 + last + 1).to_bytes(4, 'big'))
"""


@pytest.mark.parametrize(
    ('agent', 'opens'),
    [
        (f'{_ONE_ROW}\n{_HALF_A_CHANGE}\nos._exit(0)', "'file:app.db?mode=ro', uri=True"),
        (_IN_THE_LOG, "'file:app.db?immutable=1', uri=True"),
        (_IN_THE_LOG, "'file:app.db?nolock=1', uri=True"),
        (_LOCKED, "'app.db', timeout=0"),
        (_BY_A_NEWER_SQLITE, "'app.db'"),
    ],
    ids=[
        'it may not write',
        'it looks past the log',
        'without locks',
        'locked',
        'a newer SQLite',
    ],
)
def test_so_does_one_that_it_cannot_read_in_its_own_way(
    local_dg: DeepGym, agent: str, opens: str
) -> None:
    """Also if it has opened the file in the usual way before, and catches SQLite's error."""
    verifier = f"""
{_OPENS}
try: found = rows(sqlite3.connect({opens}))
except sqlite3.Error: found = None
assert found == 1"""
    assert _verdict(_score(local_dg, verifier, agent)) == _NO_VERDICT


@pytest.mark.parametrize(
    'agent',
    [
        _WITH_AN_OWN.format('create table t(a collate own primary key) without rowid'),
        _WITH_AN_OWN.format('create view t as select own() as a'),
        _WITH_AN_OWN.format(_A_COLUMN),
        _WITH_AN_OWN.format('create virtual table t using fts5(a)') + _A_MODULE,
    ],
    ids=['an order', 'a function', 'one in a column', 'a module'],
)
def test_so_does_one_that_needs_what_the_verifier_lacks(local_dg: DeepGym, agent: str) -> None:
    result = _score(local_dg, f'right = rows({_OPENS}) == 1{_JUDGES}', agent)
    assert _verdict(result) == _NO_VERDICT


_IN_A_FORK = """
def ask(_):
    try: raise ConnectionError('no network')
    except OSError: raise ValueError('no judge')
get_context('fork').Pool(1).map(ask, [0])"""


@pytest.mark.parametrize(
    ('crashes', 'error_type'),
    [
        ("open('/no/such/file')", 'runtime_error'),
        ('raise MemoryError', 'runtime_error'),
        ("raise TimeoutError('too slow')", 'timeout'),
        ('import no_such_package', 'import_error'),
        (
            """
try: raise ConnectionError('no network')
except OSError: raise ValueError('no judge')""",
            'runtime_error',
        ),
        pytest.param(_IN_A_FORK, 'runtime_error', marks=_only_linux),
        (
            f"""
try: {_OPENS}.execute('select b from t')
except sqlite3.Error: raise ConnectionError('no network')""",
            'runtime_error',
        ),
        (
            """
try: sqlite3.connect('file:app.db?mode=ro', uri=True).execute('drop table t')
except sqlite3.Error: raise ValueError('not emptied')""",
            'runtime_error',
        ),
        ("raise RuntimeError('the judge answered 500')", 'runtime_error'),
        ("json.loads('<html>')", 'runtime_error'),
        (
            "sqlite3.connect('file:app.db?mode=ro', uri=True).execute('drop table t')",
            'runtime_error',
        ),
        (f'{_OPENS}.execute("attach \'/no/such/own.db\' as own")', 'runtime_error'),
        (f'(db := {_OPENS}).set_progress_handler(lambda: 1, 1); rows(db)', 'runtime_error'),
        (
            f"(db := {_OPENS}).execute('begin exclusive'); "
            "rows(sqlite3.connect('app.db', timeout=0))",
            'runtime_error',
        ),
        (
            f"(db := {_OPENS}).execute('pragma max_page_count=1'); "
            "db.execute('create table more(a)')",
            'runtime_error',
        ),
    ],
    ids=[
        'a file',
        'memory',
        'time',
        'a package',
        'the network',
        'the network, in a fork',
        'the network, for want of a table',
        'its own, as it may not write',
        'a judge',
        'its reply',
        'it may not write',
        'one of its own, attached',
        'its own time limit',
        'a lock',
        'a full disk',
    ],
)
def test_an_error_with_another_reason_gives_no_verdict(
    local_dg: DeepGym, crashes: str, error_type: str
) -> None:
    result = _score(local_dg, f'right = rows({_OPENS}) == 1\n{crashes}{_JUDGES}')
    assert _verdict(result) == (None, error_type)


@pytest.mark.parametrize(
    ('ends', 'said'),
    [
        ('time.sleep(30)', 'timed out'),
        ('os.kill(os.getpid(), 9)', 'exit_code=-9'),  # as the system does it without memory
        ("sys.exit('no room for the report')", 'did not produce valid JSON'),
    ],
    ids=['too late', 'killed', 'with a text'],
)
def test_so_does_any_end_but_an_error(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch, ends: str, said: str
) -> None:
    monkeypatch.setattr('deepgym.session.DEADLINE_GRACE_S', 0)
    with pytest.raises(VerifierError, match=said):
        _score(local_dg, f'right = rows({_OPENS}) == 1\n{ends}', seconds=3)


def test_so_does_a_function_without_a_result(local_dg: DeepGym) -> None:
    result = _score(local_dg, f'def verify(path): rows({_OPENS})', shape='verify_function')
    assert _verdict(result) == (None, 'verifier_error')


def test_the_guard_does_not_wait_at_a_pipe(local_dg: DeepGym) -> None:
    result = _score(local_dg, f'rows({_OPENS})', "os.mkfifo('app.db')")
    assert _verdict(result) == _NO_VERDICT  # SQLite says at once that it can't read it.


def test_a_guard_that_cannot_look_stops_nothing(local_dg: DeepGym) -> None:
    """The verifier has put something in the place of a function that the look needs."""
    verifier = f"""
{_OPENS}
with mock.patch('os.path.realpath', side_effect=KeyError):
    db = {_OPENS}
right = rows(db) == 1{_JUDGES}"""
    assert _score(local_dg, verifier).score == 1.0
    assert _verdict(_score(local_dg, verifier, agent='')) == _NO_VERDICT


def test_a_working_folder_that_is_gone_is_not_the_agents(local_dg: DeepGym) -> None:
    verifier = f"""
os.chdir(place := tempfile.mkdtemp())
os.rmdir(place)
try:
    sqlite3.connect('own.db')
except sqlite3.OperationalError:
    right = rows(sqlite3.connect(file)) == 1
{_JUDGES}"""
    assert _score(local_dg, verifier).score == 1.0
