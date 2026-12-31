"""What a build says of its agent's session: the model, and why there is no gym or one that the
gate cannot take, with the command that comes next."""

import json
import sys
from pathlib import Path

import pytest

from deepgym.factory.approval import APPROVAL_FILE
from deepgym.factory.build_record import NoGymError
from deepgym.factory.build_store import load_builds
from deepgym.factory.builder import build
from tests import test_builder

pytestmark = test_builder.pytestmark  # The host's home is the test's folder, as there.

_KEY = 'plainProviderKey'  # Only the build knows it is a key: it looks like none.
_SAID = 'No change here has a request.\n\x1b[2JI looked at 40 commits with plain\u200bProviderKey.'
_SHOWN = 'No change here has a request.\n[2JI looked at 40 commits with [REDACTED].'
_FIRST = {'type': 'assistant', 'message': {'content': [{'type': 'text', 'text': 'I start.'}]}}
_CLAUDE = [_FIRST, {'type': 'result', 'subtype': 'success', 'result': _SAID}]
_CODEX = [
    {'type': 'item.completed', 'item': {'id': str(at), 'type': 'agent_message', 'text': text}}
    for at, text in enumerate(('I start.', _SAID))
]


def _stand_in(
    agent: str, events: list[dict], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Put a CLI on the PATH that prints *events* and ends, and keep its trace in the test."""
    fake = tmp_path / 'bin' / agent
    fake.parent.mkdir()
    lines = '\n'.join(map(json.dumps, events))
    fake.write_text(f'#!{sys.executable}\nprint({lines!r})\n')
    fake.chmod(0o755)
    monkeypatch.setenv('PATH', str(fake.parent))
    monkeypatch.setenv('ANTHROPIC_API_KEY' if agent == 'claude' else 'OPENAI_API_KEY', _KEY)
    monkeypatch.setattr('deepgym.console.episode_store.DEFAULT_DB_PATH', tmp_path / 'console.db')


@pytest.mark.parametrize(
    ('agent', 'headless', 'events', 'said'),
    [
        ('claude', True, _CLAUDE, f'The agent said last: {_SHOWN}\n'),
        ('codex', True, _CODEX, f'The agent said last: {_SHOWN}\n'),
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
    _stand_in(agent, events, tmp_path, monkeypatch)
    source, out = tmp_path / 'source.py', tmp_path / 'out'
    source.touch()

    with pytest.raises(NoGymError) as ended:
        build(str(source), agent, out, headless=headless, mode='docker')

    envs = out.resolve() / 'envs'
    reason, following = str(ended.value), ended.value.following
    assert reason == f'The session ended and left no gym in {envs}.'
    # The same command alone would end there again, unless a person ended the session early.
    first = 'Next: if the agent gave a reason, settle that first, or the build ends there again. '
    assert following.startswith(said + first)
    then = f'Then: DEEPGYM_BUILDS_DIR={builds_dir} deepgym build {source} --agent {agent} '
    assert following.splitlines()[-1].startswith(then)
    (record,) = load_builds(builds_dir)
    # The app shows the session itself, with what the agent said last, below this reason.
    assert (record.status, record.error) == ('agent_stopped', reason)


@pytest.mark.parametrize(
    ('agent', 'source', 'reads'),
    [
        (
            'codex',
            'https://github.com/un33k/python-slugify',
            " Codex's commands can only read from github.com: pages and files, and repositories "
            'with git clone without --filter. A POST is refused with a 403, and so is a URL at '
            'http:// or with %2F in its path.',
        ),
        (
            'codex',
            'http://127.0.0.1:9/team/project.git',
            " Codex's commands can only read pages and files from 127.0.0.1. A POST is refused, "
            'and so is git clone.',
        ),
        ('claude', 'https://github.com/un33k/python-slugify', ''),
    ],
)
def test_a_codex_build_from_an_address_without_a_gym_says_what_codex_cannot_get_there(
    agent: str,
    source: str,
    reads: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    builds_dir: Path,
) -> None:
    """The reason is what the terminal and the app show. Its cases with the real Codex:
    test_builder_codex_network_cli.py."""
    _stand_in(agent, {'claude': _CLAUDE, 'codex': _CODEX}[agent], tmp_path, monkeypatch)
    with pytest.raises(NoGymError) as ended:
        build(source, agent, tmp_path / 'out', headless=True, mode='docker')
    more = ' If the gym needs more, download the source yourself and give the build the folder.'
    none = f'The session ended and left no gym in {(tmp_path / "out").resolve() / "envs"}.'
    assert str(ended.value) == none + (reads + more if reads else '')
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
        f'(gym / "task.md").touch()\n{planted}\n'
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


_STARTS = {'type': 'system', 'subtype': 'init', 'model': 'claude-stand-in-9\x1b[2J'}


@pytest.mark.parametrize(
    ('agent', 'headless', 'events', 'named'),
    [
        ('claude', True, [_STARTS, _FIRST, _STARTS], ['claude-stand-in-9[2J']),  # Said once.
        ('claude', True, [_FIRST], []),
        ('codex', True, _CODEX, []),  # The first note says that it takes its default.
        ('claude', False, [_STARTS], []),  # Its own screen names it.
    ],
    ids=['named', 'not-named', 'codex', 'terminal'],
)
def test_a_headless_build_says_which_model_writes_the_gym(
    agent: str,
    headless: bool,
    events: list[dict],
    named: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    builds_dir: Path,
) -> None:
    _stand_in(agent, events, tmp_path, monkeypatch)
    source = tmp_path / 'source.py'
    source.touch()
    with pytest.raises(NoGymError):
        build(str(source), agent, tmp_path / 'out', headless=headless, mode='docker')
    said = [line for line in capsys.readouterr().out.splitlines() if line.startswith('Model: ')]
    assert said == [
        f'Model: {name}, the default for your login or key. A build takes no model from your '
        'settings.'
        for name in named
    ]
