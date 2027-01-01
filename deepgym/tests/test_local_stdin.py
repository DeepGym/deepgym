"""What runs on this machine has an empty stdin, as in a container. It waits for nobody who types,
and it needs no terminal."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import deepgym

# A program that runs each kind once. It writes into the file argv[1] whether the stdin of each was
# /dev/null.
_HOST = """
import asyncio, json, os, shlex, sys
from pathlib import Path
from deepgym import Action, AsyncDeepGym, DeepGym, Environment, MultiTurnEnvironment
from deepgym.process_groups import watcher

looks = 'import os; empty = os.path.samestat(os.fstat(0), os.stat(os.devnull))'
judged = "{'score': 1, 'passed': True, 'details': str(empty)}"
command = f'{shlex.quote(sys.executable)} -c {shlex.quote(looks + "; print(empty)")}'
long = '#' + 'x' * 40_000  # No command line takes it, so it goes another way.
steps = MultiTurnEnvironment(
    task='t',
    setup_script=f'{command} > setup.txt {long}',
    final_verifier_code=f'{looks}\\nimport json; print(json.dumps({judged}))',
)
gym = Environment(task='t', verifier_code=f'{looks}\\nreturn {judged}')
dg, said = DeepGym(mode='local'), {}
with dg.session(steps) as session:
    session.start()

    def run(command):
        return session.step(Action(action_type='bash', content=command)).observation.content.strip()

    said['a setup script'] = run('cat setup.txt')
    said['a command'] = run(command)
    said['a long command'] = run(f'{command} {long}')
    open_files = os.listdir('/dev/fd')
    said['whether our own pipe may stay'] = str(watcher().stdin.fileno() > 2)
    said['whether that leaves no file open'] = str(os.listdir('/dev/fd') == open_files)
    os.closerange(0, 3)  # A program may also close them later.
    said['a long command after that'] = run(f'{command} {long}')
    os.closerange(0, 3)
    said["a session's verifier"] = session.score().output
said['a verifier'] = dg.run(gym, 'x = 1').output
said['an asynchronous one'] = asyncio.run(AsyncDeepGym(mode='local').run(gym, 'x = 1')).output
Path(sys.argv[1]).write_text(json.dumps(said))
"""


@pytest.mark.parametrize('closed', ['', '<&-', '>&- 2>&-', '<&- >&- 2>&-'])
def test_a_local_run_has_an_empty_stdin(closed: str, tmp_path: Path) -> None:
    """Whatever somebody has typed for the program that starts it, and whichever of its own standard
    files are *closed*."""
    said = tmp_path / 'said.json'
    source = str(Path(deepgym.__file__).parents[1])
    subprocess.run(
        ['sh', '-c', f'exec "$@" {closed}', 'sh', sys.executable, '-c', _HOST, str(said)],
        env={**os.environ, 'PYTHONPATH': source},
        input=b'typed',
        timeout=120,
        check=True,
    )

    assert set(json.loads(said.read_text()).values()) == {'True'}
