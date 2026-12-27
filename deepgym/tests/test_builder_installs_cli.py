"""The real Codex laid out on disk as each usual way of installing it does, started as a build
starts it, with a stand-in model (test_builder_codex_cli.py says how): its commands run, and what
lies beside it in ~/.codex stays closed. Skipped without Codex. Run with Codex 0.177.4 and 0.180.0
on macOS and Debian 12.
"""

import os
import shutil
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from deepgym.factory.builder_start import check_cli
from tests.codex_stand_in import run_codex
from tests.test_builder_codex_cli import _run
from tests.test_builder_reads_cli import _cli, _record, pytestmark, source

__all__ = ['pytestmark', 'source']  # Fixtures, bound here so pytest finds them.
# The part of pnpm 10's start script that starts the program.
_PNPM = """#!/bin/sh
basedir=$(dirname "$0")
if [ -x "$basedir/node" ]; then
  exec "$basedir/node"  "$basedir/global/codex/node_modules/@openai/codex/bin/codex.js" "$@"
else
  exec node  "$basedir/global/codex/node_modules/@openai/codex/bin/codex.js" "$@"
fi
"""


def _copy(folder: Path, to: Path) -> Path:
    """A copy of *folder* at *to*, without the packages inside it."""
    skipped = shutil.ignore_patterns('node_modules')
    return shutil.copytree(folder, to, ignore=skipped, copy_function=_put)


def _put(file: str, to: str) -> None:
    """Codex takes 300 MB: a hard link does where the file's owner and its disk allow one."""
    try:
        os.link(file, to)
    except OSError:
        shutil.copy2(file, to)


def _link(path: Path, to: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(to)


def _homebrew(first: Path, program: Path, root: Path) -> Path:
    cask = _copy(program, root / 'brew/Caskroom/codex/1')
    _link(root / 'brew/bin/codex', cask / 'bin/codex')
    return root / 'brew/bin'


def _own_installer(first: Path, program: Path, root: Path) -> Path:
    standalone = root / '.codex/packages/standalone'
    _link(standalone / 'current', _copy(program, standalone / 'releases/1'))
    _link(root / '.local/bin/codex', standalone / 'current/bin/codex')
    return root / '.local/bin'


def _beside(first: Path, program: Path, root: Path) -> Path:
    """As a local npm, bun and yarn do."""
    modules = root / 'project/node_modules'
    _copy(first, modules / '@openai/codex')
    _copy(program.parents[1], modules / '@openai' / _name(program))
    _link(modules / '.bin/codex', modules / '@openai/codex/bin/codex.js')
    return modules / '.bin'


def _pnpm(first: Path, program: Path, root: Path) -> Path:
    store = root / 'pnpm/global'
    _copy(first, store / 'codex/node_modules/@openai/codex')
    second = _copy(program.parents[1], store / 'program/node_modules/@openai/codex')
    _link(store / 'codex/node_modules/@openai' / _name(program), second)
    shim = root / 'pnpm/codex'
    shim.write_text(_PNPM)
    shim.chmod(0o755)
    return shim.parent


def _name(program: Path) -> str:
    """The name of the npm package that holds *program*, without its scope."""
    return program.parents[1].name


@pytest.fixture
def root(tmp_path: Path) -> Iterator[Path]:
    """The test's folder, without its Codex afterwards: pytest keeps it for three runs."""
    yield tmp_path
    for name in ('brew', '.codex', 'project', 'pnpm'):
        shutil.rmtree(tmp_path / name, ignore_errors=True)


@pytest.mark.parametrize('lay_out', [_homebrew, _own_installer, _beside, _pnpm])
def test_a_codex_installed_in_any_usual_way_runs_a_builds_commands(
    lay_out: Callable[[Path, Path, Path], Path],
    source: Path,
    root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = Path(os.path.realpath(_cli('codex'))).parents[1]
    if first.parent.name != '@openai':
        pytest.skip('Codex is not from npm here')
    second = [*first.glob('node_modules/@openai/codex-*'), *first.parent.glob('codex-*')]
    (program,) = second[0].glob('vendor/*')
    monkeypatch.setenv('HOME', str(tmp_path))
    folder = lay_out(first, program, root)
    monkeypatch.setenv('PATH', os.pathsep.join([str(folder), os.environ['PATH']]))
    monkeypatch.setattr('deepgym.factory.host_cli.check_cli', check_cli)
    private = [tmp_path / '.codex' / name for name in ('auth.json', 'config.toml', 'sessions/s')]
    for path in private:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"CANARY": 1}')

    workspace, argv, env = _record('codex', source, tmp_path, monkeypatch)
    look = f'cat {" ".join(map(str, private))} > read.txt; deepgym --version > version.txt'
    run_codex(argv[: argv.index('--')], workspace, env, _run(look))

    assert (workspace / 'version.txt').read_text().startswith('deepgym ')
    assert (workspace / 'read.txt').read_text() == ''
