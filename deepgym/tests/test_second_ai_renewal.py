"""``deepgym qa ENV --second-ai claude`` when the Claude Code login is renewed on this machine while
the second AI writes: it goes on with the new one, as a build does (test_builder_renewal.py)."""

import json
from collections.abc import Callable
from pathlib import Path
from subprocess import CompletedProcess

import pytest

from deepgym.factory import second_ai
from tests import second_ai_stand_in, test_builder
from tests.second_ai_stand_in import ANSWERS, StandIn
from tests.test_answer_inputs import gym as gym_fixture  # noqa: F401
from tests.test_builder_renewal import (
    _NOTE,
    _SESSION,
    _WELL,
    ONE,
    REFUSAL,
    TWO,
    keep_login,
    kinds,
    says,
)
from tests.test_factory import _cli

pytestmark = test_builder.pytestmark  # The host's CLI homes are the test's, as there.
claude, gym = second_ai_stand_in.claude, second_ai_stand_in.gym  # Bound here for pytest.

_RECORD = 'reports/*.second-ai/*/session.jsonl'


class Session:
    """Stands in for each run of the CLI: it says its login and writes an answer. The first login is
    refused after that. The one on this machine is *then* by that time."""

    def __init__(self, home: Path, then: str) -> None:
        self.home, self.then = home, then
        self.starts: list[list[str]] = []
        self.kept = ''  # The session's record as the last run starts.

    def __call__(
        self,
        argv: list[str],
        workspace: Path,
        env: dict[str, str],
        *,
        on_line: Callable[[str], None],
        **options: object,
    ) -> CompletedProcess[str]:
        login = env['CLAUDE_CODE_OAUTH_TOKEN']
        name, end = ('right_1', REFUSAL) if login == ONE else ('wrong_2', [_WELL])
        self.starts.append(argv)
        (record,) = self.home.glob(_RECORD)
        self.kept = record.read_text()
        (workspace / f'answers/{name}.diff').write_text(ANSWERS[f'{name}.diff'])
        begins = {'type': 'system', 'subtype': 'init', 'model': 'a-model', **_SESSION}
        printed = [f'{json.dumps(event)}\n' for event in (begins, says(f'I am {login}.'), *end)]
        for line in printed:
            on_line(line)
        keep_login(self.home, self.then)
        return CompletedProcess(argv, int(login == ONE), ''.join(printed))


@pytest.fixture
def ask(
    gym: Path,
    claude: StandIn,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> Callable[[str], tuple[Session, str, list[dict]]]:
    """Asks a second AI, on a machine that has the first login and then another one. Returns its
    runs, what the command says beside its report, and the kept session."""
    monkeypatch.delenv('ANTHROPIC_API_KEY')
    keep_login(tmp_path, ONE)

    def ask(then: str) -> tuple[Session, str, list[dict]]:
        session = Session(tmp_path, then)
        monkeypatch.setattr(second_ai, 'run_cli', session)
        assert _cli('qa', str(gym), '--reruns', '0', '--second-ai', 'claude', '--json') == 0
        told = capsys.readouterr()
        assert json.loads(told.out)[0]['status'] == 'pass'
        (record,) = tmp_path.glob(_RECORD)
        return session, told.err, [json.loads(line) for line in record.read_text().splitlines()]

    return ask


def test_a_second_ai_goes_on_where_it_stopped(ask: Callable) -> None:
    session, said, kept = ask(TWO)

    first, second = session.starts
    assert second[:-1] == [*first[:-2], '--resume', 'its-session', '--']
    assert 'Go on where you stopped.' in second[-1]
    assert _NOTE in session.kept
    assert (said.count(f'{_NOTE}\n'), said.count('Model: a-model')) == (1, 1)
    assert 'Meant as wrong: wrong_2.diff\n' in said and 'Meant as right: right_1.diff\n' in said
    assert 'ended early' not in said
    shown = 'I am [REDACTED].'
    assert kinds(kept) == ['init', shown, _NOTE, 'init', shown, 'success']


@pytest.mark.parametrize(
    ('then', 'own'), [(ONE, {}), (TWO, {'CLAUDE_CODE_OAUTH_TOKEN': ONE})], ids=['no new', 'own']
)
def test_a_second_ai_ends_early_without_a_new_login(
    then: str, own: dict[str, str], ask: Callable, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name, token in own.items():
        monkeypatch.setenv(name, token)

    session, said, _ = ask(then)

    assert len(session.starts) == 1
    assert 'The second AI ended early, so some of its answers can be missing. Failed to' in said
    assert 'Meant as right: right_1.diff\n' in said
