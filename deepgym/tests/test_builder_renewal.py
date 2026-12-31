"""A headless build whose Claude Code login is renewed on this machine while it runs: the model API
refuses the copy that the build has, and the build goes on with the new one. Every login here is
made up."""

import json
import os
import shlex
import shutil
import time
from collections.abc import Sequence
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import Mock

import pytest

from deepgym.console.episode_store import read_held_traces
from deepgym.factory.build_record import BuildRecord, NoGymError
from deepgym.factory.build_store import load_builds, read_events
from deepgym.factory.builder import build
from deepgym.factory.builder_process import run_cli
from tests import repair_stand_in, test_builder
from tests.build_records import a_report
from tests.repair_stand_in import Agent, repaired
from tests.test_builder import _install
from tests.test_builder_vertex import _VERTEX

source = test_builder.source  # The same fixtures, bound here so pytest finds them by name.
gym_fixture, gym = repair_stand_in.gym_fixture, repair_stand_in.gym
agent, hole = repair_stand_in.agent, repair_stand_in.hole
pytestmark = test_builder.pytestmark  # The host's CLI homes are the test's, as there.

ONE, TWO, THREE = 'the-first-login', 'the-second-login', 'the-third-login'
_LOGINS = ('CLAUDE_CODE_OAUTH_TOKEN', 'ANTHROPIC_API_KEY')
_Kept = tuple[str | None, float] | tuple[str | None, float, int]
"""What :func:`keep_login` takes."""
_NOTE = "Claude Code's login was renewed on this machine. The build goes on with the new one."
_SAID = 'Failed to authenticate: OAuth token revoked.'
_SESSION = {'session_id': 'its-session'}
_WELL = {'type': 'result', 'subtype': 'success', 'is_error': False, 'result': 'Done.', **_SESSION}


def failure(error: str, status: int) -> list[dict]:
    """How a session ends whose request the model API refuses, as Claude Code 2.1.358 prints it,
    shortened: a new try, a message of its own, and the result."""
    again = {'type': 'system', 'subtype': 'api_retry', 'error_status': status, 'error': error}
    words = {'model': '<synthetic>', 'content': [{'type': 'text', 'text': _SAID}]}
    own = {'type': 'assistant', 'message': words, 'error': error, 'api_error_status': status}
    end = {**_WELL, 'is_error': True, 'api_error_status': status, 'result': _SAID}
    return [again | _SESSION, own | _SESSION, end]


REFUSAL = failure('authentication_failed', 403)


def says(text: str) -> dict:
    return {
        'type': 'assistant',
        'message': {'content': [{'type': 'text', 'text': text}]},
        **_SESSION,
    }


def kinds(events: Sequence[dict]) -> list[str]:
    """What each event of a kept session is, or what the agent says there."""
    return [
        event.get('stdout')
        or event.get('error')
        or event.get('subtype')
        or event['message']['content'][0]['text']
        for event in events
    ]


def keep_login(home: Path, token: str | None, hours: float = 1, mode: int = 0o600) -> None:
    """Make *token* the login that Claude Code keeps on this machine, or none."""
    path = home / '.claude/.credentials.json'
    path.parent.mkdir(exist_ok=True)
    login = {'accessToken': token, 'expiresAt': (time.time() + hours * 3600) * 1000}
    path.write_text(json.dumps({'claudeAiOauth': login} if token else {}))
    path.chmod(mode)


class Claude:
    """Stands in for each run of the CLI. It leaves a *gym*, says its login, and ends as *ends* has
    it for that one, else well. By then the login on this machine is the next of *renewals*."""

    def __init__(self, home: Path, gym: Path) -> None:
        self.home, self.gym = home, gym
        self.renewals: list[_Kept] = []
        self.ends: dict[str, list[dict]] = {ONE: REFUSAL}
        self.starts: list[list[str]] = []
        self.logins: list[str] = []
        self.live: list[list[dict]] = []
        """The kept session as each run began, and as it ended."""

    def __call__(
        self, argv: list[str], workspace: Path, env: dict[str, str], **options: object
    ) -> CompletedProcess[str]:
        login = next((env[name] for name in _LOGINS if name in env), ONE)  # On Vertex it has none.
        assert login not in self.logins, 'It was refused already.'
        self.starts.append(argv)
        self.logins.append(login)
        (record,) = load_builds(self.home / 'builds')
        self.live.append(read_events(self.home / 'builds', record.id))
        begins = {'type': 'system', 'subtype': 'init', 'model': 'a-model', **_SESSION}
        ends = self.ends.get(login, [_WELL])
        printed = [f'{json.dumps(event)}\n' for event in (begins, says(f'I am {login}.'), *ends)]
        if options['headless']:
            for line in printed:
                options['on_line'](line)
        self.live.append(read_events(self.home / 'builds', record.id))
        shutil.copytree(self.gym, workspace / 'envs/pass_at_k', dirs_exist_ok=True)
        if self.renewals:
            keep_login(self.home, *self.renewals.pop(0))
        output = ''.join(printed) if options['headless'] else None
        return CompletedProcess(argv, int(ends != [_WELL]), output)


@pytest.fixture
def claude(
    tmp_path: Path, source: Path, monkeypatch: pytest.MonkeyPatch, builds_dir: Path
) -> Claude:
    """On a machine with the first login, where the gate passes any gym."""
    _install('claude', source, '', tmp_path, monkeypatch)
    monkeypatch.delenv('ANTHROPIC_API_KEY')
    keep_login(tmp_path, ONE)
    claude = Claude(tmp_path, source)
    monkeypatch.setattr('deepgym.factory.builder_steps.run_cli', claude)
    gate = Mock(return_value=a_report('pass'))
    monkeypatch.setattr('deepgym.factory.builder.gate_build', gate)
    return claude


def _build(source: Path, claude: Claude, *, headless: bool = True) -> BuildRecord:
    out = claude.home / 'out'
    return build(str(source), 'claude', out, headless=headless, mode='docker')


def test_a_build_goes_on_where_it_stopped(
    source: Path, claude: Claude, capfd: pytest.CaptureFixture[str]
) -> None:
    claude.renewals = [(TWO, 1)]

    record = _build(source, claude)

    first, second = claude.starts
    assert claude.logins == [ONE, TWO]
    go_on = 'The login was renewed. Go on where you stopped.'
    assert second == [*first[:-2], '--resume', 'its-session', '--', go_on]
    assert (record.status, record.error) == ('gate_passed', None)
    out, _ = capfd.readouterr()
    assert (out.count(f'{_NOTE}\n'), out.count('Model: a-model')) == (1, 1)


def test_the_record_and_the_trace_hold_one_session_without_the_refusal(
    source: Path, claude: Claude, builds_dir: Path
) -> None:
    claude.renewals = [(TWO, 1)]

    record = _build(source, claude)

    session = read_events(builds_dir, record.id)
    shown = 'I am [REDACTED].'
    before = ['init', shown]
    assert kinds(session) == [*before, _NOTE, 'init', shown, 'success']
    assert session[-1] == _WELL
    # Nor did the page show the refusal while the build ran.
    assert [kinds(live) for live in claude.live] == [
        [],
        before,
        [*before, _NOTE],
        [*before, _NOTE, 'init', shown, 'success'],
    ]
    (trace,) = read_held_traces(claude.home / 'console.db').traces
    assert trace.trace_id == record.trace_id and trace.error is None
    (step,) = trace.steps
    assert list(step.action.events) == session
    assert step.action.content == shlex.join(claude.starts[0])


def test_no_login_that_a_build_used_is_kept(source: Path, claude: Claude, builds_dir: Path) -> None:
    claude.renewals, claude.ends[TWO] = [(TWO, 1), (THREE, 1)], REFUSAL

    _build(source, claude)

    assert claude.logins == [ONE, TWO, THREE]
    kept = [path.read_bytes() for path in builds_dir.rglob('*') if path.is_file()]
    kept += [(claude.home / 'console.db').read_bytes(), json.dumps(claude.live).encode()]
    assert not [login for login in claude.logins for data in kept if login.encode() in data]


@pytest.mark.parametrize(
    ('renewals', 'used'),
    [
        ([], [ONE]),
        ([(None, 1)], [ONE]),  # Signed out.
        ([(TWO, -1)], [ONE]),  # Expired.
        pytest.param(
            [(TWO, 1, 0)],
            [ONE],
            marks=pytest.mark.skipif(os.geteuid() == 0, reason='root reads any file'),
        ),
        ([(TWO, 1)], [ONE, TWO]),
        ([(TWO, 1), (ONE, 1)], [ONE, TWO]),
    ],
    ids=['same', 'signed out', 'expired', 'unreadable', 'refused too', 'the first again'],
)
def test_a_refused_login_ends_the_build_when_there_is_no_other_one(
    renewals: list[_Kept],
    used: list[str],
    source: Path,
    claude: Claude,
    builds_dir: Path,
) -> None:
    claude.renewals, claude.ends[TWO] = renewals, REFUSAL

    with pytest.raises(NoGymError) as ended:
        _build(source, claude)

    assert claude.logins == used
    error = str(ended.value)
    assert error.startswith(f'claude exited with code 1. QA did not run. It said: {_SAID} It sig')
    assert 'start `claude`, which renews it or asks you to sign in, and run the comm' in error
    assert error.endswith(f' What it wrote is in {claude.home / "out"}.')
    (record,) = load_builds(builds_dir)
    assert record.status == 'agent_crashed'
    # The page says how it ended.
    end = ['authentication_failed', 'authentication_failed', 'success']
    assert kinds(read_events(builds_dir, record.id))[-3:] == end


@pytest.mark.parametrize(
    'ends',
    [
        failure('oauth_org_not_allowed', 403),
        failure('billing_error', 400),
        failure('rate_limit', 429),
        [REFUSAL[0], says('That try went through.'), {**_WELL, 'is_error': True}],
        [],
    ],
    ids=['no access', 'no credit', 'a limit', 'refused before', 'a crash'],
)
def test_a_session_that_ends_for_another_reason_ends_the_build(
    ends: list[dict], source: Path, claude: Claude
) -> None:
    claude.renewals, claude.ends = [(TWO, 1)], {ONE: ends}

    with pytest.raises(NoGymError):
        _build(source, claude)

    assert claude.logins == [ONE]


@pytest.mark.parametrize(
    'own',
    [{'CLAUDE_CODE_OAUTH_TOKEN': ONE}, {'ANTHROPIC_API_KEY': ONE}, _VERTEX],
    ids=['token', 'key', 'vertex'],
)
def test_a_login_of_your_own_gives_way_to_no_other(
    own: dict[str, str], source: Path, claude: Claude, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name, value in own.items():
        monkeypatch.setenv(name, value)
    keep_login(claude.home, TWO)

    with pytest.raises(NoGymError) as ended:
        _build(source, claude)

    assert claude.logins == [ONE]
    assert str(ended.value) == f'claude exited with code 1. QA did not run. It said: {_SAID}'


def test_a_build_in_a_terminal_is_not_started_again(source: Path, claude: Claude) -> None:
    claude.renewals = [(TWO, 1)]

    with pytest.raises(NoGymError, match='^claude exited with code 1'):
        _build(source, claude, headless=False)

    assert claude.logins == [ONE]


def test_a_repair_goes_on_too(
    gym: Path, hole: str, agent: Agent, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv('ANTHROPIC_API_KEY')
    keep_login(tmp_path, ONE)
    refused = CompletedProcess([], 1, ''.join(f'{json.dumps(event)}\n' for event in REFUSAL))

    def run(argv: list[str], *place: object, **options: object) -> CompletedProcess[str]:
        if '--resume' in argv:
            return run_cli(argv, *place, **options)
        keep_login(tmp_path, TWO)
        return refused

    monkeypatch.setattr('deepgym.factory.builder_steps.run_cli', run)

    assert repaired(gym) == 0

    options = agent.saw().arguments
    assert options[options.index('--resume') + 1] == 'its-session'
