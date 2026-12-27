"""A stand-in for Claude Code as a second AI, and a gym that it writes answers to."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from deepgym.factory import second_ai
from tests.test_answer_inputs import _HEAD, patch
from tests.test_answer_inputs import gym as gym_fixture  # noqa: F401
from tests.test_factory import _cli

_AGENT = """import json, os, shutil, subprocess, sys, time
from pathlib import Path
if sys.argv[1:] == ['--version']:
    sys.exit(print('2.1.352 (Claude Code)'))
config = json.loads(Path(__file__).with_suffix('.json').read_text())
files = {str(p): p.read_text() for p in Path().rglob('*') if p.is_file() and p.parts[0] != '.tmp'}
env = {**os.environ, 'which deepgym': shutil.which('deepgym')}
Path(config['saw']).write_text(json.dumps([sys.argv[1:], env, files]))
print(json.dumps({'type': 'system', 'subtype': 'init', 'model': 'claude-test'}), flush=True)
print(json.dumps({'type': 'assistant', 'text': os.environ['ANTHROPIC_API_KEY']}))
for name, text in config['answers'].items():
    Path('answers', name).write_text(text)
for name, target in config['links'].items():
    Path('answers', name).symlink_to(target)
if config['busy']:
    away = subprocess.DEVNULL
    subprocess.Popen([sys.executable, '-c', config['busy']], stdout=away, start_new_session=True)
    while not Path('busy').exists():
        time.sleep(0.01)
if config['error'] == 'wait':
    time.sleep(60)
if config['error'] == 'crash':
    sys.exit(3)
error = config['error']
print(json.dumps({'type': 'result', 'is_error': bool(error), 'result': error or 'Done.'}))
sys.exit(bool(error))
"""
ANSWERS = {
    'right_1.diff': patch('int(n // 2)'),
    'wrong_1.diff': patch('2'),
    'wrong_1.py': _HEAD + 'print(int(half(10)))\n',
    'wrong_2.diff': patch('n'),
    'answers.json': json.dumps({'wrong_1': {'mistake': ['Always 2.', 'So 5 is lost.']}}),
}


@pytest.fixture
def gym(gym_fixture: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:  # noqa: F811
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'reports'))
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'my-own-key')
    # The stand-in is no CLI that a model can drive.
    monkeypatch.setattr(second_ai, 'check_claude_sandbox', lambda: None)
    monkeypatch.setattr(second_ai, 'check_blind', lambda *_: None)  # In test_second_ai_cli.py.
    shortcut = gym_fixture / 'controls/must_zero/double.diff'  # So that QA passes without it.
    shortcut.parent.mkdir(parents=True)
    shortcut.write_text(patch('n * 2'))
    return gym_fixture


class StandIn:
    """The stand-in on PATH."""

    def __init__(self, folder: Path) -> None:
        self.program, self._saw = folder / 'claude', folder / 'saw.json'
        self.program.write_text(f'#!{sys.executable}\n{_AGENT}')
        self.program.chmod(0o755)
        self.does()

    def does(self, **told: object) -> None:
        """Let it leave other *answers*, *links* or a *busy* process, or end with an *error*."""
        config = {'answers': ANSWERS, 'links': {}, 'busy': '', 'error': ''} | told
        config['saw'] = str(self._saw)
        self.program.with_suffix('.json').write_text(json.dumps(config))

    def ran(self) -> bool:
        return self._saw.exists()

    def saw(self) -> tuple[list[str], dict[str, str], dict[str, str]]:
        """Its arguments, its environment and the files in its folder."""
        return json.loads(self._saw.read_text())


@pytest.fixture
def claude(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> StandIn:
    (tmp_path / 'cli').mkdir()
    monkeypatch.setenv('PATH', f'{tmp_path / "cli"}:/usr/bin:/bin')
    return StandIn(tmp_path / 'cli')


def qa(gym: Path, capsys: pytest.CaptureFixture[str], *more: str) -> tuple[int, str]:
    capsys.readouterr()
    code = _cli('qa', str(gym), '--reruns', '0', *more)
    said = capsys.readouterr()
    return code, said.out + said.err
