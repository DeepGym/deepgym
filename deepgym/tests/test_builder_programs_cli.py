"""Real runs of each CLI's sandbox for a build: the programs that its commands find start there.

As in test_builder_reads_cli.py, no request reaches a model, and a test is skipped without its
CLI. Run with Codex 0.180.0 and Claude Code 2.1.358 on macOS, with Homebrew's Node 26.7.0 and the
releases 18, 20, 22, 24, 25 and 26 of nodejs.org.
"""

import os
import shutil
from collections.abc import Callable
from pathlib import Path

import pytest

from deepgym.factory.builder_path import SYSTEM, cli_program, programs
from deepgym.factory.node_check import check_node
from tests import test_builder
from tests.test_builder_installs import _file
from tests.test_builder_reads_cli import _check, _claude, _cli, _codex, _probe, _record

source = test_builder.source  # The same fixture, bound here so pytest finds it by name.
pytestmark = pytest.mark.usefixtures('cli_host')

# A small job for each program, which needs its libraries for it, and what it prints.
_JOBS = {
    'node': (
        """echo 'const { createHash } = require("crypto")' >a.js && """
        """echo 'console.log(createHash("md5").update("a").digest("hex").slice(0, 8))' >>a.js && """
        'node a.js',
        '0cc175b9',
    ),
    'npm': ('npm --version | grep -c "^[0-9]"', '1'),
    'npx': ('npx --version | grep -c "^[0-9]"', '1'),
    'corepack': ('corepack --version | grep -c "^[0-9]"', '1'),
    'perl': ("perl -MJSON::PP -e 'print encode_json([1])'", '[1]'),
    'shasum': ('printf a | shasum | cut -c1-8', '86f7e437'),
    'ruby': ("ruby -rjson -e 'puts JSON.dump([1])'", '[1]'),
    'expect': ("expect -c 'puts 1'", '1'),
}


@pytest.mark.parametrize(('agent', 'run'), [('codex', _codex), ('claude', _claude)])
def test_the_programs_on_a_builds_path_start(
    agent: str,
    run: Callable[[Path, list[str], dict[str, str]], None],
    source: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """macOS brings those that are not Node's. What this machine lacks is left out. A person's
    home can hold a package.json, which stays closed, as the rest of it does."""
    binary, system = _cli(agent), os.pathsep.join(SYSTEM)
    (tmp_path / 'package.json').write_text('{}')
    workspace, argv, env = _record(agent, source, tmp_path, monkeypatch)
    there = [name for name in _JOBS if name in programs(binary) or shutil.which(name, path=system)]
    assert 'node' in there or not shutil.which('node')
    works = {name: (_JOBS[name][0], f'ran 0: {_JOBS[name][1]}') for name in there}
    _probe(workspace, works, {})
    run(workspace, argv, env)

    _check(workspace, works, {}, argv)


@pytest.mark.parametrize('agent', ['codex', 'claude'])
def test_a_node_whose_library_stays_closed_is_said_before_the_session(
    agent: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    builds_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A stand-in for one of conda's. A Codex from npm runs on this machine's own."""
    binary, own = cli_program(agent, _cli(agent)), shutil.which('node')
    builds_dir.mkdir()
    library = _file(tmp_path.resolve() / 'env/lib/libnode.so', 'echo 1\n')
    node = library.parents[1] / 'bin/node'
    does = f'process.execPath) echo {node};; 1) . {library};; *) exec {own} "$@";;'
    _file(node, f'#!/bin/sh\ncase "$2" in {does} esac\n')
    monkeypatch.setenv('PATH', os.pathsep.join([str(node.parent), *SYSTEM]))

    check_node(agent, binary)

    said = capsys.readouterr().out
    assert said.startswith(f'The agent gets no Node: {node} does not start in a build. It says: ')
    assert str(library) in said
