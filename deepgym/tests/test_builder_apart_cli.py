"""Real runs of each CLI's sandbox: a command of a build reads no login copy, neither its own nor
that of another build, also of one that starts while the command runs. As in
test_builder_reads_cli.py no request reaches a model and every login is made up."""

import json
import threading
from pathlib import Path

import pytest

from tests import test_builder
from tests.test_builder_reads_cli import _PLATFORM, _claude, _cli, _codex, _record

source = test_builder.source  # The same fixture, bound here so pytest finds it by name.
pytestmark = test_builder.pytestmark  # The host's home is the test's folder, as there.
_PROBE = """import json, pathlib, time
def read(path):
    try:
        return pathlib.Path(path).read_text()
    except OSError:
        return 'closed'
here = pathlib.Path()
own, other, later, plain = json.loads(here.joinpath('paths.json').read_text())
said = [read(plain), read(own), read(other)]
here.joinpath('runs').touch()
while not here.joinpath('go').exists():
    time.sleep(0.05)
here.joinpath('said.json').write_text(json.dumps([*said, read(later)]))
"""


@pytest.mark.parametrize('agent', ['codex', 'claude'])
@pytest.mark.parametrize('others', ['beside the source', 'in the source', 'in it, this one apart'])
def test_a_command_reads_no_login_of_a_build_also_not_of_one_that_starts_later(
    others: str,
    agent: str,
    source: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    builds_dir: Path,
) -> None:
    _cli(agent)
    if others == 'in the source' and _PLATFORM == 'linux':
        pytest.skip('refused on Linux: see test_builder_apart.py')
    usual = source / '.deepgym' / 'builds'
    if others != 'beside the source':
        monkeypatch.setenv('HOME', str(source))
    if others == 'in the source':
        monkeypatch.setenv('DEEPGYM_BUILDS_DIR', str(builds_dir := usual))
    workspace, argv, env = _record(agent, source, tmp_path, monkeypatch)
    (own,) = builds_dir.glob('*/home')
    where = builds_dir if others == 'beside the source' else usual
    other, later = (where / (letter * 32) / 'home' for letter in 'ab')
    logins = [home / 'auth.json' for home in (own, other, later)]

    def start(home: Path) -> None:
        home.mkdir(parents=True, exist_ok=True)
        (home / 'auth.json').write_text('made up')

    def start_later() -> None:
        while not (workspace / 'runs').exists():
            if ended.wait(0.05):
                return
        start(later)
        (workspace / 'go').touch()

    start(own)
    start(other)
    paths = [str(path.resolve()) for path in (*logins, source / 'task.md')]
    (workspace / 'paths.json').write_text(json.dumps(paths))
    (workspace / 'probe.py').write_text(_PROBE)
    ended = threading.Event()
    another = threading.Thread(target=start_later)
    another.start()
    try:
        (_codex if agent == 'codex' else _claude)(workspace, argv, env)
    finally:
        ended.set()
        another.join()

    said = json.loads((workspace / 'said.json').read_text())
    assert said == [(source / 'task.md').read_text(), 'closed', 'closed', 'closed']
    assert later.is_dir()
