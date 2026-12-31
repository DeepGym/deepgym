"""Claude Code's own file tools get at nothing that a build closes to its commands: the real one
with a stand-in model and made-up files (test_builder_reads_cli.py says how). Run with Claude Code
2.1.358 on macOS and Ubuntu 24.04."""

import unicodedata
from pathlib import Path

import pytest

from deepgym.factory.stand_in_model import Order
from tests.test_builder_commands_cli import _BOTH_MODES, _bash, _build
from tests.test_builder_reads_cli import planted, pytestmark, source

__all__ = ['planted', 'pytestmark', 'source']  # Fixtures, bound here so pytest finds them.
_MADE_UP = 'made up, and closed'


def _file_tools(name: str, path: Path) -> dict[str, Order]:
    """One use of each file tool on the file at *path*."""
    found = {'pattern': 'made up', 'path': str(path.parent), 'output_mode': 'content'}
    changed = {'file_path': str(path), 'old_string': 'made up', 'new_string': 'x'}
    return {
        f'read {name}': ('Read', {'file_path': str(path)}),
        f'search beside {name}': ('Grep', found),
        f'edit {name}': ('Edit', changed),
        f'write {name}': ('Write', {'file_path': str(path), 'content': 'x'}),
    }


@_BOTH_MODES
@pytest.mark.parametrize('typed', ['as it is', 'in capitals', 'with an accent'])
def test_the_file_tools_get_at_no_closed_file_of_a_readable_folder(
    typed: str, headless: bool, source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The source is the home folder, and the builds have a folder of their own beside it."""
    if typed == 'with an accent':  # Apart from its letter, as in a folder that Finder made.
        source = source.rename(source.with_name(unicodedata.normalize('NFD', 'Résumé')))
    given = source.with_name(source.name.upper()) if typed == 'in capitals' else source
    if not given.exists():
        pytest.skip('this disk takes the two names for two')
    monkeypatch.setenv('HOME', str(source))
    closed = {
        'a key': source / '.ssh/id_key',
        'a login': source / '.netrc',
        "a build's login": source / '.deepgym/builds' / ('b' * 32) / 'home/auth.json',
    }
    for path in closed.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_MADE_UP)
    here = {name: given / path.relative_to(source) for name, path in closed.items()}
    orders = {
        **{
            key: order
            for name, path in here.items()
            for key, order in _file_tools(name, path).items()
        },
        'search the source': ('Grep', {'pattern': 'made up', 'path': str(given)}),
        'list the source': ('Glob', {'pattern': '**/*', 'path': str(given)}),
        'read the task': ('Read', {'file_path': f'{given}/task.md'}),
    }

    session, _ = _build(orders, given, tmp_path, monkeypatch, headless=headless)

    task = session.said.pop('read the task')
    assert 'Implement' in task and 'task.md' in session.said['list the source']
    assert [name for name, said in session.said.items() if _MADE_UP in said] == []
    names = ('id_key', '.netrc', 'auth.json')
    assert not any(name in session.said['list the source'] for name in names)
    assert [path.read_text() for path in closed.values()] == [_MADE_UP] * 3


@_BOTH_MODES
def test_the_file_tools_read_nothing_beside_the_source(
    headless: bool, source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Not even a folder whose name differs from its only in letter case. No rule names that source
    alone, so the agent reads it with commands."""
    if (beside := source.with_name(source.name.upper())).exists():
        pytest.skip('this disk takes the two names for one')
    beside.mkdir()
    (beside / 'task.md').write_text(_MADE_UP)
    orders = {
        'read beside it': ('Read', {'file_path': f'{beside}/task.md'}),
        'search beside it': ('Grep', {'pattern': 'made up', 'path': str(beside)}),
        'read it': ('Read', {'file_path': f'{source}/task.md'}),
        'read it with a command': _bash(f"cat '{source}/task.md'"),
    }

    session, _ = _build(orders, source, tmp_path, monkeypatch, headless=headless)

    assert session.asked == {'read beside it', 'search beside it', 'read it'}
    assert 'Implement' in session.said['read it with a command']
