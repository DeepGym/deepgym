"""What ``deepgym screen`` says before its first attempt: first whether the agent can run the gym at
all, then which option is missing, and last what this machine lacks."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from tests.claude_answers import TOKEN, own_claude
from tests.test_factory import _cli
from tests.test_harbor import HELLO

ONE_ANSWER = 'fizzbuzz'
SESSION, SHELL, API, DESKTOP, NO_TOOL = (
    f'gyms.py:{name}' for name in ('SESSION', 'SHELL', 'API', 'DESKTOP', 'NO_TOOL')
)
HARBOR = str(HELLO)
LOCAL = ('--mode', 'local', '--allow-local-exec')
CREDENTIAL = (
    'A CLI agent in a sandbox needs --allow-model-credentials or --host-relay, one of them. Other '
    'agents use neither'
)
HARBORS = (
    'For a Harbor task a CLI agent needs --mode e2b --host-relay, and not --allow-model-credentials'
)
NO_MODE = (
    '--mode is missing. It says where the answers are graded: apple, docker, modal, e2b or '
    'daytona, or local with --allow-local-exec, which is this machine'
)

GYMS = """
from deepgym.models import MultiTurnEnvironment
from tests.http_app import app_env

SHELL = MultiTurnEnvironment(task='t', final_verifier_code='')
SESSION = SHELL.model_copy(update={'cli_provider_egress': True})
API = app_env('http://127.0.0.1:1')
DESKTOP = SHELL.model_copy(update={'desktop': True, 'os': 'windows'})
NO_TOOL = SHELL.model_copy(update={'allowed_actions': {'done'}})
"""


@pytest.fixture(autouse=True)
def a_host_without_keys(bare_host: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """It has no SDK, no key, and no CLI but those of the test. No screen starts there."""
    (bin_folder := bare_host / 'bin').mkdir()
    monkeypatch.chdir(bare_host)
    monkeypatch.setenv('PATH', str(bin_folder))
    monkeypatch.setattr('deepgym.cli.local_isolation_kind', lambda: 'bwrap')  # not on this PATH
    monkeypatch.setattr('deepgym.DeepGym', Mock(side_effect=RuntimeError('it starts')))
    for name in ('anthropic', 'openai'):
        monkeypatch.setitem(sys.modules, name, None)
    Path('gyms.py').write_text(GYMS)
    return bin_folder


@pytest.fixture
def signed_in(a_host_without_keys: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    own_claude(a_host_without_keys, [])
    monkeypatch.setenv('CLAUDE_CODE_OAUTH_TOKEN', TOKEN)


@pytest.fixture
def says(capsys: pytest.CaptureFixture[str]):
    """All that a screen with these arguments says, which starts nothing. The folder that it is in
    is left out."""

    def says(*arguments: str) -> str:
        assert _cli('screen', '--model', 'some-model', *arguments) == 2
        out, err = capsys.readouterr()
        assert out == ''
        return err.rstrip('\n').replace(f'{Path.cwd()}/', '')

    return says


@pytest.mark.parametrize(
    ('gym', 'agent', 'why', 'able'),
    [
        (
            ONE_ANSWER,
            'codex',
            'fizzbuzz takes a single answer, and Codex cannot run without its shell',
            'anthropic-completion, openai-completion, claude-code',
        ),
        (
            ONE_ANSWER,
            'anthropic-tool',
            'fizzbuzz is single-turn; Anthropic API tools runs multi-turn environments',
            'anthropic-completion, openai-completion, claude-code',
        ),
        (
            SESSION,
            'anthropic-completion',
            'gyms.py:SESSION is multi-turn; Anthropic reply runs single-turn environments',
            'anthropic-tool, openai-tool, claude-code, codex',
        ),
        (
            SHELL,
            'codex',
            'gyms.py:SHELL does not allow CLI provider egress, which Codex CLI needs',
            'anthropic-tool, openai-tool, claude-code',
        ),
        (
            SHELL,
            'claude-code --host-relay',
            'gyms.py:SHELL does not allow CLI provider egress, which Claude Code CLI needs',
            'anthropic-tool, openai-tool, claude-code without --host-relay',
        ),
        (
            NO_TOOL,
            'claude-code',
            'gyms.py:NO_TOOL has no tool for a model: the environment declares no API tools, and '
            'does not allow done together with bash, code or write_file',
            'none',
        ),
        (
            DESKTOP,
            'claude-code',
            'gyms.py:DESKTOP is computer-use; Claude Code CLI runs multi-turn environments',
            'anthropic-computer, openai-computer',
        ),
        (
            DESKTOP,
            'openai-tool',
            'gyms.py:DESKTOP is computer-use; OpenAI API tools runs multi-turn environments',
            'anthropic-computer, openai-computer',
        ),
    ],
)
def test_an_agent_that_cannot_run_the_gym_is_told_before_all_else_which_ones_can(
    gym: str, agent: str, why: str, able: str, says
) -> None:
    """No key and no option helps against that, and none of them is there."""
    assert says(gym, '--agent', *agent.split()) == f'Error: {why}. Agents that can: {able}'


@pytest.mark.parametrize('agent', ['claude-code', 'openai-completion'])
def test_a_missing_mode_comes_before_a_missing_key(agent: str, says) -> None:
    assert says(ONE_ANSWER, '--agent', agent) == f'Error: {NO_MODE}'


def test_local_grading_is_asked_for_before_a_key(says) -> None:
    said = says(ONE_ANSWER, '--agent', 'claude-code', '--mode', 'local')
    assert 'or pass --allow-local-exec to accept the risk' in said and 'PATH' not in said


@pytest.mark.parametrize(
    ('gyms', 'agent', 'flags', 'why'),
    [
        ([ONE_ANSWER, SHELL, API], 'claude-code', [], None),  # No sandbox sees its login.
        ([ONE_ANSWER], 'claude-code', ['--host-relay'], None),
        ([SESSION], 'claude-code', ['--host-relay'], None),
        ([SESSION], 'codex', ['--allow-model-credentials'], None),
        ([SESSION], 'codex', [], CREDENTIAL),
        ([ONE_ANSWER, HARBOR], 'claude-code', [], HARBORS),
        ([HARBOR], 'codex', ['--host-relay', '--allow-model-credentials'], HARBORS),
        ([HARBOR], 'openai-completion', ['--host-relay'], CREDENTIAL),
        ([SESSION], 'claude-code', ['--host-relay', '--allow-model-credentials'], CREDENTIAL),
        ([ONE_ANSWER], 'claude-code', ['--host-relay', '--allow-model-credentials'], CREDENTIAL),
        ([ONE_ANSWER], 'openai-completion', ['--host-relay'], CREDENTIAL),
    ],
)
def test_only_a_cli_agent_in_a_sandbox_needs_a_credential_choice(
    gyms: list[str], agent: str, flags: list[str], why: str | None, says, signed_in: None
) -> None:
    said = says(*gyms, '--agent', agent, *flags, '--mode', 'docker')
    assert said == f'Error: {why}' if why else CREDENTIAL not in said


@pytest.mark.parametrize(
    ('gym', 'agent', 'flags', 'why'),
    [
        (
            ONE_ANSWER,
            'claude-code',
            ['--gate'],
            '--effort and --gate do not go together: a gate asks for the highest effort',
        ),
        (
            SESSION,
            'codex',
            ['--host-relay'],
            'codex takes no --effort: its CLI picks the highest level by itself',
        ),
    ],
    ids=['gate', 'codex'],
)
def test_an_effort_that_cannot_be_asked_for_is_refused(
    gym: str, agent: str, flags: list[str], why: str, says
) -> None:
    """Before anything that a further option or a key would help against."""
    assert says(gym, '--agent', agent, *flags, '--effort', 'low') == f'Error: {why}'


@pytest.mark.parametrize('agent', ['anthropic-tool', 'openai-tool', 'claude-code'])
def test_a_model_never_runs_its_commands_on_this_machine(agent: str, says) -> None:
    """A local session has no sandbox, so --allow-local-exec does not help there. In a sandbox the
    screen goes on to what this machine lacks, and a gym with API tools does so anywhere."""
    refused = says(SHELL, '--agent', agent, *LOCAL)
    assert refused == (
        'Error: gyms.py:SHELL lets a model run commands, and a session has no sandbox in local '
        'mode. Run it in mode apple, docker, modal, e2b or daytona'
    )
    for allowed in ([SHELL, '--mode', 'docker'], [API, *LOCAL]):
        said = says(*allowed, '--agent', agent)
        assert said.startswith(f"Error: --agent {agent} can't call some-model: ")


def test_a_cli_agents_sandbox_is_never_this_machine(says, signed_in: None) -> None:
    said = says(SESSION, '--agent', 'claude-code', '--host-relay', *LOCAL)
    assert said == 'Error: CLI agents require an isolated sandbox provider'


@pytest.mark.parametrize('gym', [ONE_ANSWER, SHELL, API])
def test_claude_code_needs_nothing_here_but_its_login(gym: str, says, signed_in: None) -> None:
    """No SDK and no key: in a sandbox it would need the first."""
    assert says(gym, '--agent', 'claude-code', '--mode', 'docker') == 'Error: it starts'


def test_where_it_works_in_a_sandbox_too_it_needs_the_same_as_there(says, signed_in: None) -> None:
    inside = ('--allow-model-credentials', '--mode', 'docker')
    said = says(ONE_ANSWER, SESSION, '--agent', 'claude-code', *inside)
    assert said.startswith("Error: --agent claude-code can't call some-model: ")
    assert 'anthropic' in said


@pytest.mark.parametrize(
    ('gyms', 'instead'),
    [
        ([ONE_ANSWER], '. With an API key, use --agent anthropic-completion'),
        ([SHELL, API], '. With an API key, use --agent anthropic-tool'),
        ([ONE_ANSWER, SHELL], ''),
    ],
)
def test_without_a_claude_code_the_screen_does_not_start(
    gyms: list[str], instead: str, says
) -> None:
    assert says(*gyms, '--agent', 'claude-code', '--mode', 'docker') == (
        "Error: --agent claude-code can't call some-model: claude is not on PATH. Install and sign "
        f'in to the CLI first{instead}'
    )


def test_without_a_login_the_screen_does_not_start(a_host_without_keys: Path, says) -> None:
    own_claude(a_host_without_keys, [])

    said = says(ONE_ANSWER, '--agent', 'claude-code', *LOCAL)

    assert said.startswith("Error: --agent claude-code can't call some-model: ")
    assert 'CLAUDE_CODE_OAUTH_TOKEN' in said and said.endswith('use --agent anthropic-completion')


def test_a_gate_goes_on_without_the_claude_code_of_its_second_model(
    says, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Python 3.10 can't import the one while the other, imported before, is None.
    for name in ('anthropic', 'openai'):
        monkeypatch.delitem(sys.modules, name)
    pytest.importorskip('openai')
    monkeypatch.setenv('OPENAI_API_KEY', TOKEN)
    second = ('--gate', '--second-model', 'other', '--second-agent', 'claude-code')

    warned, stopped = says(ONE_ANSWER, *second, *LOCAL).splitlines()

    assert warned.startswith("Warning: --second-agent claude-code can't call other: claude is not ")
    assert stopped == 'Error: it starts'


def test_a_session_on_the_host_relay_may_get_its_login_later(says) -> None:
    said = says(SESSION, '--agent', 'claude-code', '--host-relay', '--mode', 'docker')

    warned, stopped = said.splitlines()
    assert warned.startswith('Warning: --agent claude-code may fail to call some-model: ')
    assert 'CLAUDE_CODE_OAUTH_TOKEN' in warned and stopped == 'Error: it starts'
