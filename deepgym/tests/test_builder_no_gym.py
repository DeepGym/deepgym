"""An agent that leaves no gym, or one that the gate cannot take: the build says why, and ends
with the command that comes next."""

import json
import sys
from pathlib import Path

import pytest

from deepgym.factory.approval import APPROVAL_FILE
from deepgym.factory.build_ending import NoGymError
from deepgym.factory.build_store import load_builds
from deepgym.factory.builder import build
from tests import test_builder

pytestmark = test_builder.pytestmark  # The host's home is the test's folder, as there.

_KEY = 'plainProviderKey'  # Only the build knows it is a key: it looks like none.
_SAID = f'No change here has a request.\n\x1b[2JI looked at 40 commits with {_KEY}.'
_SHOWN = 'No change here has a request.\n[2JI looked at 40 commits with [REDACTED].'
_FIRST = {'type': 'assistant', 'message': {'content': [{'type': 'text', 'text': 'I start.'}]}}
_CLAUDE = [_FIRST, {'type': 'result', 'subtype': 'success', 'result': _SAID}]
_CODEX = [
    {'type': 'item.completed', 'item': {'id': str(at), 'type': 'agent_message', 'text': text}}
    for at, text in enumerate(('I start.', _SAID))
]


@pytest.mark.parametrize(
    ('agent', 'headless', 'events', 'said'),
    [
        ('claude', True, _CLAUDE, f' The agent said last: {_SHOWN}'),
        ('codex', True, _CODEX, f' The agent said last: {_SHOWN}'),
        ('claude', True, [], ''),
        ('claude', False, _CLAUDE, ''),  # The person at the terminal has read it.
    ],
    ids=['claude', 'codex', 'silent', 'terminal'],
)
def test_a_build_without_a_gym_repeats_what_the_agent_said_last(
    agent: str,
    headless: bool,
    events: list[dict],
    said: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    builds_dir: Path,
) -> None:
    fake = tmp_path / 'bin' / agent
    fake.parent.mkdir()
    lines = '\n'.join(map(json.dumps, events))
    fake.write_text(f'#!{sys.executable}\nprint({lines!r})\n')
    fake.chmod(0o755)
    monkeypatch.setenv('PATH', str(fake.parent))
    monkeypatch.setenv('ANTHROPIC_API_KEY' if agent == 'claude' else 'OPENAI_API_KEY', _KEY)
    monkeypatch.setattr('deepgym.console.episode_store.DEFAULT_DB_PATH', tmp_path / 'console.db')
    source, out = tmp_path / 'source.py', tmp_path / 'out'
    source.touch()

    with pytest.raises(NoGymError) as ended:
        build(str(source), agent, out, headless=headless, mode='docker')

    envs = out.resolve() / 'envs'
    assert str(ended.value) == (
        f'The agent left no gym in {envs}, so there is nothing to check.{said}'
    )
    assert load_builds(builds_dir)[0].error == str(ended.value)


@pytest.mark.parametrize(
    ('planted', 'said', 'copied'),
    [
        ('(gym / ".git").mkdir()', 'what looks like Git metadata', False),
        ('(gym / "notes").symlink_to("/etc")', 'symlink', False),
        (f'(gym / {APPROVAL_FILE!r}).touch()', 'Human approval is a separate step', True),
    ],
    ids=['git', 'link', 'approval'],
)
def test_a_gym_that_holds_what_none_may_ends_with_the_command_to_check_it_again(
    planted: str,
    said: str,
    copied: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    builds_dir: Path,
) -> None:
    fake = tmp_path / 'bin' / 'claude'
    fake.parent.mkdir()
    fake.write_text(
        f'#!{sys.executable}\nfrom pathlib import Path\ngym = Path("envs/cents")\ngym.mkdir()\n'
        f'{planted}\n'
    )
    fake.chmod(0o755)
    monkeypatch.setenv('PATH', str(fake.parent))
    monkeypatch.setenv('ANTHROPIC_API_KEY', _KEY)
    source, out = tmp_path / 'source.py', tmp_path / 'out'
    source.touch()

    with pytest.raises(NoGymError, match=said) as ended:
        build(str(source), 'claude', out, headless=False, mode='docker')

    (record,) = load_builds(builds_dir)
    assert record.status == 'gate_failed'  # The agent left the gym so.
    assert bool(record.gym_path) == copied
    folder = record.gym_path or out.resolve() / 'envs' / 'cents'
    assert ended.value.following == (
        f'Next: correct the gym, then run deepgym qa {folder} --mutants --mode docker'
    )
