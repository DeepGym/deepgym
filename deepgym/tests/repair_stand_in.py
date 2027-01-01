"""A gym with a hole that a person has settled, and a stand-in for Claude Code that repairs it as a
test tells it to."""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import NamedTuple

import pytest

from tests.test_answer_inputs import _HEAD, _VERIFIER, patch
from tests.test_answer_inputs import gym as gym_fixture  # noqa: F401
from tests.test_factory import _cli

_AGENT = """import json, subprocess, sys
from pathlib import Path
if sys.argv[1:] == ['--version']:
    sys.exit(print('2.1.352 (Claude Code)'))
config = json.loads(Path(__file__).with_suffix('.json').read_text())
got = {str(p): p.read_text() for p in Path().rglob('*') if p.is_file() and p.suffix != '.lock'}
for name, text in config['writes'].items():
    path = Path('envs/halves', name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
qa = ['deepgym', 'qa', 'envs/halves', '--mode', 'local']
asked = subprocess.run(qa, capture_output=True, text=True)
cases = ''.join(p.read_text() for p in Path('qa').rglob('*.cases.txt'))
run = ['deepgym', 'run', 'envs/halves', '--solution', f'envs/halves/{config["tries"]}']
tried = subprocess.run(run, capture_output=True, text=True).stdout if config['tries'] else ''
saw = [sys.argv[1:], got, asked.stdout + asked.stderr, cases, tried]
Path(config['saw']).write_text(json.dumps(saw))
said = {'content': [{'type': 'text', 'text': 'I added some numbers.'}]}
print(json.dumps({'type': 'assistant', 'message': said}))
print(json.dumps({'type': 'result', 'is_error': False, 'result': 'I added some numbers.'}))
"""
NUMBERS = "[('four', 4, 2), ('ten', 10, 5), ('below zero', -3, -2), ('odd', 7, 3)]"
INPUT = _HEAD + 'print(int(half(10)))\n'
KEEP = 'Keep the old cases as they are, and add new ones beside them'


def verifier(numbers: str = NUMBERS, first: str = '') -> str:
    """One that tries these *numbers*. The line *first* runs before them, and knows the ``source``
    of the answer."""
    head, _, _ = _VERIFIER.partition("got = load_files(files, 'tool/core.py').half(4)\n")
    return head + (
        f'source = solution_source(solution_path)\n{first}\n'
        "half, cases = load_files(files, 'tool/core.py').half, []\n"
        f'for name, n, want in {numbers}:\n'
        '    got = half(n)\n'
        '    passed = got == want and type(got) is int\n'
        "    told = {'expected_summary': repr(want), 'actual_summary': repr(got)}\n"
        "    cases.append({'id': name, 'passed': passed, **told})\n"
        "passed = all(case['passed'] for case in cases)\n"
        "return {'score': float(passed), 'passed': passed, 'details': '', 'cases': cases}\n"
    )


class Saw(NamedTuple):
    """What the agent met."""

    arguments: list[str]
    files: dict[str, str]
    """Its workspace as it began."""
    asked: str
    """What ``deepgym qa`` said to it after its repair."""
    cases: str
    """And the list of the cases that the answers failed."""
    tried: str
    """What ``deepgym run`` said of the answer that it tried."""


class Agent:
    """The stand-in on PATH."""

    def __init__(self, folder: Path) -> None:
        self._program, self._saw = folder / 'claude', folder / 'saw.json'
        self._program.write_text(f'#!{sys.executable}\n{_AGENT}')
        self._program.chmod(0o755)
        self.writes({'verifier.py': verifier()})

    def writes(self, files: Mapping[str, str], tries: str = '') -> None:
        """Let it leave these *files* in its copy of the gym, and try one of them as an answer."""
        config = {'writes': dict(files), 'saw': str(self._saw), 'tries': tries}
        self._program.with_suffix('.json').write_text(json.dumps(config))

    def ran(self) -> bool:
        return self._saw.exists()

    def saw(self) -> Saw:
        return Saw(*json.loads(self._saw.read_text()))


@pytest.fixture
def agent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, builds_dir: Path) -> Agent:
    (tmp_path / 'cli').mkdir()
    (tmp_path / 'work').mkdir()
    monkeypatch.chdir(tmp_path / 'work')  # Where the workspace is made.
    monkeypatch.setenv('PATH', f'{tmp_path / "cli"}:/usr/bin:/bin')
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'my-own-key')
    monkeypatch.setattr('deepgym.console.episode_store.DEFAULT_DB_PATH', tmp_path / 'console.db')
    # The stand-in needs no sandbox of its own.
    monkeypatch.setattr('deepgym.factory.repair.check_ready', lambda agent, mode, image: '')
    monkeypatch.setattr('deepgym.factory.repair.check_node', lambda agent, binary: None)
    return Agent(tmp_path / 'cli')


@pytest.fixture
def gym(gym_fixture: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:  # noqa: F811
    """The gym of halves, which QA would pass without its hole."""
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'reports'))
    shortcut = gym_fixture / 'controls/must_zero/double.diff'
    shortcut.parent.mkdir(parents=True)
    shortcut.write_text(patch('n * 2'))
    return gym_fixture


def answered(gym: Path, folder: Path, **files: str) -> None:
    """Keep the answers in *folder* for *gym*: two that are right, a wrong one that fails, and
    *files*. A name that ends with ``_py`` is that of an input."""
    folder.mkdir(exist_ok=True)
    fair = {'right_1': 'int(n // 2)', 'right_2': '(n - n % 2) // 2', 'caught': 'n'}
    for name, text in ({name: patch(line) for name, line in fair.items()} | files).items():
        kind = '.py' if name.endswith('_py') else '.diff'
        (folder / f'{name.removesuffix("_py")}{kind}').write_text(text)
    said = {
        'by': 'a model',
        'mistake': 'It knows one number.',
        'sentence': 'returns a whole number',
    }
    (folder / 'answers.json').write_text(json.dumps({'two': said} if 'two' in files else {}))
    _cli('qa', str(gym), '--reruns', '0', '--answers', str(folder))


def settled(gym: Path, *names: str, word: str = 'wrong') -> None:
    why = 'it halves one number'
    assert _cli('settle', str(gym), *names, '--as', word, '--by', 'Ada', '--why', why) == 0


def repaired(gym: Path, how: str = '--headless') -> int:
    place = ['--mode', 'local', '--unsafe-local-qa', *filter(None, [how])]
    return _cli('build', '--repair', str(gym), '--agent', 'claude', *place)


@pytest.fixture
def hole(gym: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> str:
    """The name of the control that a person made of a wrong answer with full marks."""
    answered(gym, tmp_path / 'mine', two=patch('2'), two_py=INPUT)
    settled(gym, 'two')
    capsys.readouterr()
    (control,) = (gym / 'controls/must_fail').glob('*.diff')
    return f'must_fail/{control.name}'
