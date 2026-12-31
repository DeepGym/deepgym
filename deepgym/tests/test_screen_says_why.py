"""``deepgym screen`` says why it measured nothing: before it starts when the key or the SDK is
missing, and below its table when no attempt got a verdict."""

import json
import sys
import time
from pathlib import Path
from unittest.mock import Mock

import pytest

from deepgym.console.job_agents import AGENTS
from deepgym.console.schemas import AgentKind
from deepgym.screen_ready import lacking, other_agent
from deepgym.screen_table import no_verdict_lines
from deepgym.traces import load_trace, traces_dir
from tests.agents.test_api import GET_BUG, _install, function_call, response
from tests.conftest import ENVS_DIR
from tests.http_app import App
from tests.sdk_stubs import openai_sse
from tests.test_factory import _cli

NO_OPENAI_SDK = 'the openai SDK is not installed: pip install "deepgym[openai]"'
NO_ANTHROPIC_SDK = 'the anthropic SDK is not installed: pip install "deepgym[anthropic]"'
CANNOT = "--agent openai-completion can't call some-model"
OTHERS = (
    'For a Claude model, use --agent anthropic-completion, or claude-code for the Claude Code you '
    'already have'
)
KEY = 'sk-proj-' + 'A1b2C3d4E5' * 4


@pytest.fixture(autouse=True)
def in_a_temporary_folder(bare_host: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(bare_host)
    monkeypatch.setenv('DEEPGYM_TRACES_DIR', str(bare_host / 'traces'))


@pytest.fixture
def no_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    """A host without the providers' SDKs: an import of one fails."""
    for name in ('anthropic', 'openai'):
        monkeypatch.setitem(sys.modules, name, None)


def screen(*arguments: str, model: str = 'some-model') -> int:
    """The exit code of ``deepgym screen`` on this machine, one attempt at a time."""
    local = ('--mode', 'local', '--allow-local-exec', '--concurrency', '1', '--skip-start-state')
    return _cli('screen', *arguments, '--model', model, *local)


def test_a_missing_sdk_is_one_line_and_starts_nothing(
    no_sdk: None, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr('deepgym.DeepGym', None)  # nothing may start

    assert screen('fizzbuzz') == 2

    said = f'{CANNOT}: {NO_OPENAI_SDK}. OPENAI_API_KEY is not set. {OTHERS}'
    assert capsys.readouterr() == ('', f'Error: {said}\n')
    assert not Path('screen.jsonl').exists() and not Path('traces').exists()


def test_a_missing_key_is_told_first_and_the_screen_goes_on(
    capsys: pytest.CaptureFixture[str],
) -> None:
    pytest.importorskip('openai')

    assert screen('fizzbuzz', '--attempts', '2') == 2  # its attempts are not measured

    first, last = capsys.readouterr().err.splitlines()
    may_fail = CANNOT.replace("can't", 'may fail to')  # the key can come from elsewhere
    said = f'{may_fail}: OPENAI_API_KEY is not set. {OTHERS}'
    assert first == f'Warning: {said}'
    assert last.startswith('No verdict in 2 of 2 attempts: ')


def test_a_gyms_python_file_may_load_the_key(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv('OPENAI_API_KEY', '')  # so that what the file sets is undone
    monkeypatch.setattr('deepgym.DeepGym', Mock(side_effect=RuntimeError('it starts')))
    file = f"""
import os
from deepgym import load_environment

os.environ['OPENAI_API_KEY'] = {KEY!r}  # as load_dotenv() does
MINE = load_environment('fizzbuzz')
"""
    Path('gyms.py').write_text(file, encoding='utf-8')

    assert screen('gyms.py:MINE') == 2

    assert capsys.readouterr().err == 'Error: it starts\n'  # and no warning


@pytest.mark.parametrize(
    ('kind', 'sdk'),
    [
        ('openai-tool', NO_OPENAI_SDK),
        ('codex', None),  # it brings its own client
        ('anthropic-completion', NO_ANTHROPIC_SDK),
        ('claude-code', NO_ANTHROPIC_SDK),  # its model is looked up with it
    ],
)
def test_who_needs_the_sdk(
    no_sdk: None, monkeypatch: pytest.MonkeyPatch, kind: AgentKind, sdk: str | None
) -> None:
    monkeypatch.setenv('ANTHROPIC_API_KEY', KEY)
    monkeypatch.setenv('OPENAI_API_KEY', KEY)

    assert lacking(kind, host_relay=False) == (sdk, None)


@pytest.mark.parametrize(
    ('kind', 'other'),
    [
        ('openai-completion', 'anthropic-completion'),
        ('anthropic-tool', 'openai-tool'),
        ('openai-computer', 'anthropic-computer'),
        ('claude-code', 'codex'),
        ('codex', 'claude-code'),
    ],
)
def test_the_agent_named_for_another_model_does_the_same(kind: AgentKind, other: str) -> None:
    assert other_agent(kind) == other


def test_the_help_names_every_agent(capsys: pytest.CaptureFixture[str]) -> None:
    assert _cli('screen', '--help') == 0
    told = ''.join(capsys.readouterr().out.split())  # a line can break inside a name
    assert [kind for kind in AGENTS if kind not in told] == []


@pytest.mark.parametrize(
    ('name', 'value'),
    [
        ('ANTHROPIC_AUTH_TOKEN', KEY),
        ('ANTHROPIC_CUSTOM_HEADERS', f'Authorization: Bearer {KEY}'),
        ('ANTHROPIC_CUSTOM_HEADERS', f'x-team: a\nX-Api-Key: {KEY}'),
    ],
)
def test_whatever_the_sdk_signs_with_will_do(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    pytest.importorskip('anthropic')
    monkeypatch.setenv(name, value)

    assert lacking('anthropic-completion', host_relay=False) == (None, None)
    # The CLI in the sandbox gets the API key and nothing else.
    assert lacking('claude-code', host_relay=False) == (None, 'ANTHROPIC_API_KEY is not set')


def test_a_login_profile_of_the_sdk_will_do(bare_host: Path) -> None:
    pytest.importorskip('anthropic.lib.credentials')
    profiles = bare_host / '.config' / 'anthropic'
    for folder, content in {
        'configs': {'authentication': {'type': 'user_oauth'}},
        'credentials': {'access_token': KEY, 'expires_at': int(time.time()) + 3600},
    }.items():
        (profiles / folder).mkdir(parents=True)
        (profiles / folder / 'default.json').write_text(json.dumps(content), encoding='utf-8')
        (profiles / folder / 'default.json').chmod(0o600)

    assert lacking('anthropic-tool', host_relay=False) == (None, None)


def test_a_broken_login_profile_is_left_to_the_attempts(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip('anthropic.lib.credentials')
    monkeypatch.setenv('ANTHROPIC_PROFILE', 'nowhere')

    assert lacking('anthropic-completion', host_relay=False) == (None, None)


def test_a_header_that_signs_nothing_will_not_do(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip('anthropic')
    monkeypatch.setenv('ANTHROPIC_CUSTOM_HEADERS', 'x-team: a')

    lacks = lacking('anthropic-completion', host_relay=False)

    assert lacks == (None, 'ANTHROPIC_API_KEY is not set')


def test_the_host_relay_needs_the_login_of_the_hosts_cli(
    no_sdk: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    for kind, way in (('claude-code', 'CLAUDE_CODE_OAUTH_TOKEN'), ('codex', 'CODEX_API_KEY')):
        sdk, credential = lacking(kind, host_relay=True)
        assert sdk is None and way in credential

    monkeypatch.setenv('CLAUDE_CODE_OAUTH_TOKEN', KEY)  # on a login no model is looked up
    assert lacking('claude-code', host_relay=True) == (None, None)

    monkeypatch.setenv('ANTHROPIC_API_KEY', KEY)
    assert lacking('claude-code', host_relay=True) == (NO_ANTHROPIC_SDK, None)


def test_a_refused_key_is_told_once_below_the_table(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    refused = f'Incorrect API key provided: {KEY}.'
    _install(
        monkeypatch,
        'openai',
        lambda httpx, index: httpx.Response(401, json={'error': {'message': refused}}),
    )

    assert screen('fizzbuzz', 'reverse_string', '--attempts', '2') == 2

    out, err = capsys.readouterr()
    assert [line.split('\t')[:4] for line in out.splitlines()[:2]] == [
        [gym, 'unmeasured', '0 valid', '2 without verdict']
        for gym in ('fizzbuzz', 'reverse_string')
    ]
    why = 'OpenAI AuthenticationError 401: Incorrect API key provided: [REDACTED].'
    assert err == f'No verdict in 4 of 4 attempts: {why}\n'
    _, row, *_ = map(json.loads, Path('screen.jsonl').read_text(encoding='utf-8').splitlines())
    assert [attempt['details'] for attempt in row['attempts']] == [f'Not graded: {why}'] * 2
    assert row['no_verdict_reasons'] == {'provider_error': 2}


@pytest.mark.parametrize(
    ('status', 'said', 'name', 'reason'),
    [
        (404, 'model: some-model', 'NotFoundError', 'setup_error'),
        (401, 'invalid x-api-key', 'AuthenticationError', 'provider_error'),
    ],
)
def test_a_model_that_anthropic_does_not_look_up_is_told_once(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    status: int,
    said: str,
    name: str,
    reason: str,
) -> None:
    def refuse(httpx, index):  # each answer has an id of its own
        body = {'error': {'type': 'x', 'message': said}, 'request_id': f'req_{index}'}
        return httpx.Response(status, json=body)

    _install(monkeypatch, 'anthropic', refuse)

    assert screen('fizzbuzz', '--agent', 'anthropic-completion', '--attempts', '3') == 2

    assert (
        capsys.readouterr().err
        == f'No verdict in 3 of 3 attempts: Anthropic {name} {status}: {said}\n'
    )
    _, row, _ = map(json.loads, Path('screen.jsonl').read_text(encoding='utf-8').splitlines())
    assert row['no_verdict_reasons'] == {reason: 3}


def test_a_screen_that_measured_something_keeps_its_output_and_exit_code(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    answer = (ENVS_DIR / 'fizzbuzz' / 'reference_solution.py').read_text(encoding='utf-8')

    def respond(httpx, index):
        if index == 1:
            return httpx.Response(500, json={'error': {'message': 'try again'}})
        return httpx.Response(200, content=openai_sse(answer))

    _install(monkeypatch, 'openai', respond)

    assert screen('fizzbuzz', '--attempts', '3', '--min-valid', '2') == 0

    out, err = capsys.readouterr()
    row, cost, difficulty = out.splitlines()
    assert row.startswith('fizzbuzz\tsolved\t2 valid\t1 without verdict\tpass_rate=1.0\t')
    assert cost == 'Total cost: unknown (attempts: 3, no --prices file)'
    assert difficulty.startswith('Difficulty, going by some-model: easy. ')
    assert err == 'No verdict in 1 of 3 attempts: OpenAI InternalServerError 500: try again\n'


@pytest.mark.parametrize(
    ('has_sdk', 'lacks'),
    [
        (True, 'may fail to call other-model: '),
        (False, f"can't call other-model: {NO_ANTHROPIC_SDK}. "),
    ],
    ids=['no key', 'no SDK either'],
)
def test_a_gate_goes_on_without_the_key_or_the_sdk_of_its_second_model(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    has_sdk: bool,
    lacks: str,
) -> None:
    answer = (ENVS_DIR / 'fizzbuzz' / 'reference_solution.py').read_text(encoding='utf-8')
    replies = [answer, 'def fizzbuzz(n, rules):\n    return []']  # solves the first gym only
    _install(
        monkeypatch,
        'openai',
        lambda httpx, index: httpx.Response(200, content=openai_sse(replies[index])),
    )
    if not has_sdk:
        monkeypatch.setitem(sys.modules, 'anthropic', None)
    second = ('--gate', '--second-model', 'other-model', '--second-agent', 'anthropic-completion')

    assert screen('fizzbuzz', 'reverse_string', *second) == 0

    told = f'Warning: --second-agent anthropic-completion {lacks}ANTHROPIC_API_KEY is not set'
    first, last = capsys.readouterr().err.splitlines()
    assert first == (
        f'{told}. For the Claude Code you already have, use --second-agent claude-code. '
        'For an OpenAI model, use --second-agent openai-completion'
    )
    assert last.startswith('No verdict in 1 of 3 attempts: ')


def test_a_gate_says_no_difficulty(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Three misses are what it looks for, and provisional."""
    wrong = openai_sse('def fizzbuzz(n, rules):\n    return []')
    _install(monkeypatch, 'openai', lambda httpx, index: httpx.Response(200, content=wrong))

    assert screen('fizzbuzz', '--gate') == 0

    out = capsys.readouterr().out
    assert out.startswith('fizzbuzz\tout_of_reach\t3 valid') and 'Difficulty' not in out


def test_a_request_that_is_refused_after_the_first_reply_is_told_below_the_table(
    app: App, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A score of 0 for it doesn't mean that the task is hard."""
    verdict = json.dumps({'score': 1.0, 'passed': True})
    made = f'app_env({app.url!r}, final_verifier_code={f"print({verdict!r})"!r})'
    Path('gym.py').write_text(f'from tests.http_app import app_env\n\nENV = {made}\n')

    def respond(httpx, index):
        if index % 2:
            return httpx.Response(400, json={'error': {'message': f'Too long. Key: {KEY}'}})
        return httpx.Response(200, json=response(function_call('tracker', GET_BUG)))

    _install(monkeypatch, 'openai', respond)

    assert screen('gym.py:ENV', '--agent', 'openai-tool', '--attempts', '2') == 0

    why = 'OpenAI BadRequestError 400: Too long. Key: [REDACTED]'
    out, err = capsys.readouterr()
    assert err == f'Ended early and counted as not solved in 2 of 2 attempts: {why}\n'
    assert out.endswith(': not measured because the model finished no answer.\n')
    _, row, _ = map(json.loads, Path('screen.jsonl').read_text(encoding='utf-8').splitlines())
    for attempt in row['attempts']:
        assert (attempt['score'], attempt['reason'], attempt['details']) == (0.0, 'error', why)
        assert load_trace(traces_dir() / f'{attempt["trace_id"]}.jsonl').error == why


def test_reasons_that_differ_in_an_id_only_are_one() -> None:
    said = [
        'E2B failed: sandbox i6jib8dm78 \x1b[2Jnot found\nmore about it',
        None,
        'E2B failed: sandbox iqtkmq1ucc \x1b[2Jnot found',
    ]
    attempts = [{'score': None, 'reason': 'model_changed', 'details': details} for details in said]
    judged = {'score': 0.0, 'reason': None, 'details': None}

    assert no_verdict_lines([{'attempts': attempts}, {'attempts': [judged]}]) == [
        'No verdict in 2 of 4 attempts, for example: '
        r'E2B failed: sandbox i6jib8dm78 \x1b[2Jnot found',
        'No verdict in 1 of 4 attempts: model_changed',
    ]
    assert no_verdict_lines([{'attempts': [judged]}]) == []
