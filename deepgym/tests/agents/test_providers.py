"""The shared Anthropic client: the workspace header, and every place that makes a client.

No provider is called: the real SDK sends over a mock transport, or a stand-in SDK records
how its client is made.
"""

import sys
import types

import pytest

from deepgym.adversarial import BlackBoxAdversarialTester, LLMAdversarialTester
from deepgym.agents import AnthropicComputerAgent, AnthropicToolAgent, Budget
from deepgym.agents.base import BudgetTracker
from deepgym.agents.completion import anthropic_reply
from deepgym.agents.providers import (
    ANTHROPIC_HOST,
    ANTHROPIC_MAX_TOKENS,
    anthropic_client,
    anthropic_message,
)
from deepgym.core import DeepGym
from deepgym.exceptions import DeepGymError
from deepgym.models import Environment, Observation, Trajectory
from deepgym.rl_exploit_discovery import RLExploitDiscovery
from deepgym.rubric import anthropic_judge
from tests.sdk_stubs import FAKE_KEY, anthropic_sse, transport

HEADER = 'anthropic-workspace-id'
WORKSPACE = 'wrkspc_test'
ENV = Environment(task='Add numbers.', verifier_code='return 0.0\n')
SEEN = Observation(content='', step=0, screenshot='aW1hZ2U=')
UNLIMITED = Budget(max_turns=None, max_seconds=None)
TOOLS = [types.SimpleNamespace(name='app', description='The app.', input_schema={})]
SESSION = types.SimpleNamespace(
    trajectory=Trajectory(),
    tools=TOOLS,
    environment=types.SimpleNamespace(tools=TOOLS, allowed_actions={'tool', 'done'}),
)
"""A session as far as an API agent reads it before it makes its client."""


def _sent_headers(monkeypatch: pytest.MonkeyPatch, workspace: str | None):
    """The headers of the request a client sends with *workspace* in the environment."""
    pytest.importorskip('anthropic')
    httpx = transport('anthropic')
    sent = []

    def handler(request):
        sent.append(request.headers)
        return httpx.Response(
            200, headers={'content-type': 'text/event-stream'}, content=anthropic_sse('ok')
        )

    if workspace is not None:
        monkeypatch.setenv('ANTHROPIC_WORKSPACE_ID', workspace)
    client = anthropic_client(
        api_key=FAKE_KEY, http_client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    anthropic_message(
        client,
        BudgetTracker(UNLIMITED),
        None,
        model='claude-test',
        max_tokens=ANTHROPIC_MAX_TOKENS,
        messages=[{'role': 'user', 'content': 'hi'}],
    )
    (headers,) = sent
    return headers


def test_a_set_workspace_is_named_on_the_request(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _sent_headers(monkeypatch, WORKSPACE)[HEADER] == WORKSPACE


def test_a_padded_workspace_is_named_without_its_padding(monkeypatch: pytest.MonkeyPatch) -> None:
    """Padding, which a .env loader can leave, is no legal header value: the request fails."""
    assert _sent_headers(monkeypatch, f' {WORKSPACE}\n')[HEADER] == WORKSPACE


@pytest.mark.parametrize('workspace', [None, '', ' '])
def test_no_workspace_is_named_unless_one_is_set(
    monkeypatch: pytest.MonkeyPatch, workspace: str | None
) -> None:
    assert HEADER not in _sent_headers(monkeypatch, workspace)


ANTHROPIC = f'https://{ANTHROPIC_HOST}'
GATEWAY = 'https://gateway.example.test/v1'


@pytest.mark.parametrize('variable', [None, ANTHROPIC, GATEWAY])
@pytest.mark.parametrize('argument', [None, ANTHROPIC, GATEWAY])
def test_the_workspace_goes_only_where_the_sdk_sends_to_anthropic(
    monkeypatch: pytest.MonkeyPatch, argument: str | None, variable: str | None
) -> None:
    """The SDK takes its endpoint from the argument, else from its own variable."""
    pytest.importorskip('anthropic')
    monkeypatch.setenv('ANTHROPIC_WORKSPACE_ID', WORKSPACE)
    if variable:
        monkeypatch.setenv('ANTHROPIC_BASE_URL', variable)

    client = anthropic_client(api_key=FAKE_KEY, base_url=argument)

    assert (HEADER in client.default_headers) == (client.base_url.host == ANTHROPIC_HOST)


class _Made(Exception):  # noqa: N818 - a signal that stops the caller, not an error
    """Raised by the stand-in SDK once a client is made: how it was made is all a test needs."""


@pytest.fixture
def made(monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    """What the next Anthropic client is made with, in a configured workspace; making it
    stops its caller."""
    options: dict[str, object] = {}

    def client(**kwargs: object) -> None:
        options.update(kwargs)
        raise _Made

    monkeypatch.setitem(sys.modules, 'anthropic', types.SimpleNamespace(Anthropic=client))
    monkeypatch.setenv('ANTHROPIC_WORKSPACE_ID', WORKSPACE)
    monkeypatch.setenv('JUDGE_KEY', FAKE_KEY)
    return options


def llm_attack():
    return LLMAdversarialTester(DeepGym(mode='local'), api_key=FAKE_KEY).test(ENV)


def black_box_attack():
    return BlackBoxAdversarialTester(DeepGym(mode='local'), api_key=FAKE_KEY).test(ENV)


def exploit_discovery():
    return RLExploitDiscovery(DeepGym(mode='local'), api_key=FAKE_KEY).discover(ENV)


@pytest.mark.parametrize(
    'start',
    [
        llm_attack,
        black_box_attack,
        exploit_discovery,
        pytest.param(
            lambda: anthropic_judge('m', base_url='https://api.anthropic.com', key_env='JUDGE_KEY'),
            id='judge',
        ),
        pytest.param(lambda: anthropic_reply('m', 'Write solve().'), id='completion'),
        pytest.param(
            lambda: AnthropicToolAgent('m').run(SESSION, SEEN, task='T', budget=UNLIMITED),
            id='tool_agent',
        ),
        pytest.param(
            lambda: AnthropicComputerAgent('m').run(SESSION, SEEN, task='T', budget=UNLIMITED),
            id='computer_agent',
        ),
    ],
)
def test_every_client_names_the_configured_workspace(start, made: dict[str, object]) -> None:
    with pytest.raises(_Made):
        start()

    assert made['default_headers'] == {HEADER: WORKSPACE}


@pytest.mark.parametrize(
    'url',
    [
        'https://judge.example/anthropic',
        f'https://{ANTHROPIC_HOST}.judge.example',
        f'https://judge.example/{ANTHROPIC_HOST}',
    ],
)
def test_another_endpoint_is_not_told_the_workspace(url: str, made: dict[str, object]) -> None:
    with pytest.raises(_Made):
        anthropic_judge('m', base_url=url, key_env='JUDGE_KEY')

    assert 'default_headers' not in made


def test_an_endpoint_the_environment_names_is_not_told_the_workspace(
    made: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('ANTHROPIC_BASE_URL', GATEWAY)

    with pytest.raises(_Made):
        anthropic_reply('m', 'Write solve().')

    assert 'default_headers' not in made


def test_the_callers_own_headers_are_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip('anthropic')
    monkeypatch.setenv('ANTHROPIC_WORKSPACE_ID', WORKSPACE)

    client = anthropic_client(api_key=FAKE_KEY, default_headers={'x-own': 'kept'})

    assert client.default_headers['x-own'] == 'kept'
    assert client.default_headers[HEADER] == WORKSPACE


def test_a_workspace_the_caller_names_is_the_one_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip('anthropic')
    monkeypatch.setenv('ANTHROPIC_WORKSPACE_ID', WORKSPACE)

    client = anthropic_client(api_key=FAKE_KEY, default_headers={HEADER: 'wrkspc_own'})

    assert client.default_headers[HEADER] == 'wrkspc_own'


@pytest.mark.parametrize('start', [llm_attack, black_box_attack, exploit_discovery])
def test_a_client_that_cannot_be_made_is_not_reported_as_a_missing_sdk(
    start, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The SDK is there; making its client fails for want of another package."""

    def client(**kwargs: object) -> None:
        raise ImportError("Using SOCKS proxy, but the 'socksio' package is not installed.")

    monkeypatch.setitem(sys.modules, 'anthropic', types.SimpleNamespace(Anthropic=client))

    with pytest.raises(ImportError, match='socksio'):
        start()


@pytest.mark.parametrize('start', [black_box_attack, exploit_discovery])
def test_a_missing_sdk_is_still_reported_as_a_deepgym_error(
    start, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, 'anthropic', None)

    with pytest.raises(DeepGymError, match='anthropic package'):
        start()


def test_a_missing_sdk_still_leaves_the_llm_attack_not_run(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, 'anthropic', None)

    (attack,) = llm_attack().results

    assert attack.inconclusive
    assert 'anthropic package is required' in attack.details
