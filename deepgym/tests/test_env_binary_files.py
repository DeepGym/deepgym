"""Starting files that are not text: bytes or a local path in ``files``, and any file in an
env folder that is not UTF-8, reach the work directory byte for byte."""

import base64
import json
import sqlite3
from pathlib import Path
from typing import Literal

import pytest
from pydantic import ValidationError

from deepgym import DeepGym, MultiTurnEnvironment
from deepgym.api.schemas import CreateSessionRequest
from deepgym.harbor import export_environment
from deepgym.models import Action
from deepgym.registry import load_environment_dir
from deepgym.traces.schema import environment_sha256


@pytest.fixture()
def database(tmp_path: Path) -> Path:
    """A SQLite database file, which is not UTF-8 text."""
    path = tmp_path / 'source' / 'shop.db'
    path.parent.mkdir()
    with sqlite3.connect(path) as db:
        db.execute('create table orders (id integer, total real)')
        db.executemany('insert into orders values (?, ?)', [(1, 9.5), (2, 20.25)])
    return path


def test_files_take_bytes_and_a_local_path_read_when_the_environment_is_made(
    database: Path,
) -> None:
    data = database.read_bytes()
    env = MultiTurnEnvironment(
        task='t', files={'notes.txt': 'hi', 'shop.db': data, 'copy.db': database}
    )

    assert env.files == {'notes.txt': 'hi', 'shop.db': data, 'copy.db': data}
    database.unlink()  # the environment holds the bytes, not the path
    assert env.files['copy.db'] == data


def test_a_binary_file_reads_back_from_json_as_bytes(database: Path) -> None:
    """As the HTTP API's inline session spec carries one; a JSON string stays text and is
    never read as a path on the server."""
    env = MultiTurnEnvironment(task='t', files={'shop.db': database, 'hosts': '/etc/hosts'})

    assert MultiTurnEnvironment.model_validate_json(env.model_dump_json()) == env
    request = CreateSessionRequest.model_validate({'environment': env.model_dump(mode='json')})
    assert request.environment.files == env.files
    assert env.files['hosts'] == request.environment.files['hosts'] == '/etc/hosts'
    broken = [
        {'base64': 5},
        {'base64': 'aGk=!'},  # a character outside base64, which a lenient decode would skip
        {'base64': 'aGk=', 'name': 'shop.db'},
        {'bytes': 'aGk='},
    ]
    for content in broken:
        with pytest.raises(ValidationError):
            MultiTurnEnvironment(task='t', files={'shop.db': content})


@pytest.mark.parametrize('mode', ['validation', 'serialization'])
def test_the_api_schema_gives_a_file_of_bytes_as_tagged_base64(
    mode: Literal['validation', 'serialization'],
) -> None:
    schema = MultiTurnEnvironment.model_json_schema(mode=mode)['properties']['files']

    assert schema['additionalProperties']['anyOf'] == [
        {'type': 'string'},
        {
            'type': 'object',
            'properties': {'base64': {'type': 'string', 'contentEncoding': 'base64'}},
            'required': ['base64'],
            'additionalProperties': False,
        },
    ]


def test_a_session_writes_a_binary_file_byte_for_byte(database: Path) -> None:
    env = MultiTurnEnvironment(task='t', files={'data/shop.db': database})
    query = (
        'import sqlite3; db = sqlite3.connect("data/shop.db")\n'
        'print(db.execute("select sum(total) from orders").fetchone()[0])'
    )
    with DeepGym(mode='local').session(env) as session:
        session.start()
        observation, _, _ = session.step(Action(action_type='code', content=query))

    assert observation.content.strip() == '29.75'


def test_a_binary_file_fingerprints_by_its_bytes_and_never_as_text(database: Path) -> None:
    data = database.read_bytes()
    encoded = base64.b64encode(data).decode('ascii')
    env = MultiTurnEnvironment(task='t', files={'shop.db': data, 'notes.txt': 'hi'})

    assert env.model_dump(mode='json')['files'] == {
        'shop.db': {'base64': encoded},
        'notes.txt': 'hi',
    }
    text = env.model_copy(update={'files': {'shop.db': encoded, 'notes.txt': 'hi'}})
    changed = env.model_copy(update={'files': {'shop.db': data + b'\0', 'notes.txt': 'hi'}})
    fingerprints = {environment_sha256(e) for e in (env, text, changed)}
    assert len(fingerprints) == 3
    # Text files fingerprint as they did before files took bytes, and so does no file.
    assert environment_sha256(MultiTurnEnvironment(task='t', files={'notes.txt': 'hi'})) == (
        'e1793c59afd9aa863ab19f6c5c99aada51b76e657ff237e8689f728694c73b86'
    )
    assert environment_sha256(MultiTurnEnvironment(task='t')) == (
        '8e58477c131e9354622ee664883b185de56e5e0d3a8c0b71454520673e27cd0b'
    )


def test_an_env_folder_keeps_a_file_that_is_not_text_as_bytes(
    tmp_path: Path, database: Path
) -> None:
    folder = tmp_path / 'gym'
    folder.mkdir()
    (folder / 'task.md').write_text('Sum the orders.')
    (folder / 'verifier.py').write_text('print(1.0)')
    (folder / 'metadata.json').write_text(json.dumps({'type': 'multi-turn'}))
    (folder / 'notes.txt').write_bytes(b'one\r\ntwo\r\n')
    (folder / 'shop.db').write_bytes(database.read_bytes())
    (folder / 'tiny.bin').write_bytes(b'\x00\x01\r\x02')  # decodes as UTF-8, but holds a NUL
    customers = 'id,word\r\n1,naïve\r\n'.encode('latin-1')  # no NUL, but not UTF-8
    (folder / 'customers.csv').write_bytes(customers)

    env = load_environment_dir(folder)

    assert env.files == {
        'notes.txt': 'one\ntwo\n',  # text reads as before, its newlines as \n
        'shop.db': database.read_bytes(),
        'tiny.bin': b'\x00\x01\r\x02',
        'customers.csv': customers,
    }
    (folder / 'outside.db').symlink_to(database)  # a link out of the folder is still refused
    with pytest.raises(ValueError, match='outside.db links outside gym'):
        load_environment_dir(folder)


def test_harbor_export_writes_a_binary_starting_file_byte_for_byte(
    tmp_path: Path, database: Path
) -> None:
    env = MultiTurnEnvironment(
        name='orders', task='t', files={'shop.db': database}, final_verifier_code='print(1.0)'
    )

    task = export_environment(env, tmp_path / 'out')

    assert (task / 'environment/files/shop.db').read_bytes() == database.read_bytes()
