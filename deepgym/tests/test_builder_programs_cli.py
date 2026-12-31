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

from deepgym.factory.builder_path import SYSTEM, programs
from tests import test_builder
from tests.test_builder_reads_cli import _check, _claude, _cli, _codex, _probe, _record

source = test_builder.source  # The same fixtures, bound here so pytest finds them by name.
pytestmark = test_builder.pytestmark

# A small job for each program, which needs its libraries for it, and what it prints.
_JOBS = {
    'node': (
        """node -p 'require("crypto").createHash("md5").update("a").digest("hex").slice(0, 8)'""",
        '0cc175b9',
    ),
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
    """macOS brings each of them but Node. Elsewhere those that the system lacks are left out."""
    binary, system = _cli(agent), os.pathsep.join(SYSTEM)
    workspace, argv, env = _record(agent, source, tmp_path, monkeypatch)
    there = [name for name in _JOBS if name in programs(binary) or shutil.which(name, path=system)]
    works = {name: (_JOBS[name][0], f'ran 0: {_JOBS[name][1]}') for name in there}
    _probe(workspace, works, {})
    run(workspace, argv, env)

    _check(workspace, works, {}, argv)
