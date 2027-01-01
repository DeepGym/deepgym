"""A headless build whose output nobody reads any more does its work, and records it, as any other.
Only its lines are lost."""

from __future__ import annotations

import json
import os
import pty
import subprocess
from pathlib import Path

import pytest

from deepgym.factory.scaffold import scaffold
from tests.test_ctrl_c import _LONG_S, _running, _until

# A build whose gym passes.
_COMMAND = f"""
import os, sys
sys.path.insert(0, {str(Path(__file__).parents[1])!r})
os.environ |= {{'PATH': f'bin:{{os.environ["PATH"]}}', 'ANTHROPIC_API_KEY': 'not-a-real-key'}}
from deepgym.cli import main
from deepgym.factory import builder, host_cli
from tests.build_records import a_report
builder.check_ready = lambda *args: ''
builder.check_node = lambda *args: None
builder.gate_build = lambda *args, **options: a_report('pass')
host_cli.check_cli = lambda *args: '2.1.352'
main()
"""
# Its agent waits until nobody reads on, a minute at most. Then it says something and leaves a gym.
_AGENT = """#!/bin/sh
touch {folder}/works
for _ in $(seq 1200); do
    [ -e {folder}/unread ] && break
    sleep 0.05
done
rm {folder}/unread || exit 1
echo 'The agent goes on.' >&2
cp -R {folder}/gym envs/gym
"""


@pytest.fixture
def words(tmp_path: Path) -> list[str]:
    """What follows ``deepgym`` in the command."""
    scaffold('gym', 'function', tmp_path)
    (source := tmp_path / 'source.py').write_text('x = 1\n')
    (agent := tmp_path / 'bin/claude').parent.mkdir()
    agent.write_text(_AGENT.format(folder=tmp_path))
    agent.chmod(0o755)
    return ['build', str(source), '--agent', 'claude', '--headless', '--out', f'{tmp_path}/out']


def _goes_on(build: subprocess.Popen[str], folder: Path) -> dict[str, object]:
    """Let the agent of *build* go on, and return the record that the build leaves in *folder*."""
    (folder / 'unread').touch()
    build.wait(_LONG_S)
    (record,) = folder.glob('.deepgym/builds/*.json')
    return json.loads(record.read_text())


def _check_done(build: subprocess.Popen[str], record: dict[str, object]) -> None:
    assert (build.returncode, record['status'], record['exit_code']) == (0, 'gate_passed', 0)
    assert Path(record['gym_path'], 'verifier.py').exists()


@pytest.mark.parametrize('both', [False, True], ids=['stdout', 'stdout and stderr'])
def test_its_reader_leaves_after_a_line(both: bool, words: list[str], tmp_path: Path) -> None:
    with _running(tmp_path, _COMMAND, *words) as build:
        assert build.stdout.readline().startswith('Claude Code writes the gym now')
        build.stdout.close()
        if both:
            build.stderr.close()
        record = _goes_on(build, tmp_path)
        _check_done(build, record)


def test_nobody_reads_why_it_has_no_gym(words: list[str], tmp_path: Path) -> None:
    (tmp_path / 'gym').rename(tmp_path / 'gone')
    warned = ('--mode', 'local', '--unsafe-local-qa')
    with _running(tmp_path, _COMMAND, *words, *warned) as build:
        build.stdout.close()
        build.stderr.close()
        record = _goes_on(build, tmp_path)
        assert (build.returncode, record['status'], record['exit_code']) == (2, 'agent_crashed', 2)


def test_nobody_reads_why_it_is_refused(words: list[str], tmp_path: Path) -> None:
    """Its exit code still says that nothing was judged."""
    words[1] = f'{tmp_path}/none'
    with _running(tmp_path, _COMMAND, *words) as build:
        build.stdout.close()
        build.stderr.close()
        assert build.wait(_LONG_S) == 2


@pytest.mark.parametrize('hangup', [False, True], ids=['and that is all', 'with a hangup'])
def test_its_terminal_closes(hangup: bool, words: list[str], tmp_path: Path) -> None:
    """Its hangup ends the build, unless that ignores one, as after nohup."""
    ignores = 'import signal; signal.signal(signal.SIGHUP, signal.SIG_IGN)'
    terminal, its_end = pty.openpty()
    with _running(
        tmp_path, _COMMAND if hangup else ignores + _COMMAND, *words, terminal=its_end
    ) as build:
        os.close(its_end)
        _until((tmp_path / 'works').exists)
        os.close(terminal)
        record = _goes_on(build, tmp_path)

    if hangup:
        assert (build.returncode, record['status'], record['gym_path']) == (-1, 'interrupted', None)
    else:
        _check_done(build, record)


@pytest.mark.parametrize('closed', [(1,), (1, 2)], ids=['stdout', 'stdout and stderr'])
def test_its_output_is_closed_from_the_start(
    closed: tuple[int, ...], words: list[str], tmp_path: Path
) -> None:
    """As with ``>&-``."""
    start = f"""import os, sys
for stream in {closed}:
    os.close(stream)
os.execv(sys.executable, [sys.executable, '-c', *sys.argv[1:]])
"""
    with _running(tmp_path, start, _COMMAND, *words) as build:
        record = _goes_on(build, tmp_path)
        _check_done(build, record)
