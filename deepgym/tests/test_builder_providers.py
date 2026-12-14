"""Read the host Claude Code's model provider switches and endpoint as Claude Code 2.1.346 reads
them: from its environment, with its user settings' env over it."""

import json
from pathlib import Path

import pytest

from deepgym.factory.builder import build
from tests import test_builder
from tests.test_builder import _install
from tests.test_builder_homes import _build_env

source = test_builder.source  # The same fixture, bound here so pytest finds it by name.
pytestmark = test_builder.pytestmark  # The host's CLI homes are the test's, as there.


@pytest.mark.parametrize(
    ('value', 'vertex'),
    [('1', True), ('TRUE', True), (' yes ', True), ('On', True)]
    + [('0', False), ('false', False), ('', False), ('2', False)],
)
def test_a_claude_build_reads_the_vertex_switch_as_claude_code_does(
    value: str, vertex: bool, tmp_path: Path, source: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Claude Code 2.1.346 called Vertex for 1, true, yes or on, in any case and with spaces
    around, and the Anthropic API for any other value."""
    _install('claude', source, 'crash', tmp_path, monkeypatch)
    monkeypatch.setenv('ANTHROPIC_VERTEX_PROJECT_ID', 'a-project')
    monkeypatch.setenv('CLAUDE_CODE_USE_VERTEX', value)

    env = _build_env('claude', source, tmp_path)

    assert env.get('CLAUDE_CODE_USE_VERTEX') == (value if vertex else None)
    assert ('ANTHROPIC_API_KEY' in env) is not vertex


@pytest.mark.parametrize(
    'switch',
    [
        'CLAUDE_CODE_USE_BEDROCK',
        'CLAUDE_CODE_USE_MANTLE',
        'CLAUDE_CODE_USE_FOUNDRY',
        'CLAUDE_CODE_USE_ANTHROPIC_AWS',
        'CLAUDE_CODE_USE_ANTHROPIC_GOOGLE_CLOUD',
        'CLAUDE_CODE_USE_GATEWAY',
    ],
)
def test_a_claude_build_stops_on_a_provider_it_does_not_set_up(
    switch: str,
    tmp_path: Path,
    source: Path,
    monkeypatch: pytest.MonkeyPatch,
    builds_dir: Path,
) -> None:
    """Its Claude Code would send the model requests on the host's Anthropic login or key,
    billed to another account than the host's Claude Code bills. Claude Code 2.1.346 picked
    each of these providers over Vertex: a gateway too, at ``ANTHROPIC_BASE_URL``."""
    _install('claude', source, 'crash', tmp_path, monkeypatch)
    monkeypatch.setenv('CLAUDE_CODE_USE_VERTEX', '1')
    monkeypatch.setenv(switch, ' True')
    workspace = tmp_path / 'output'

    with pytest.raises(ValueError, match=f"host's Claude Code login: {switch} is on: "):
        build(str(source), 'claude', workspace, headless=True, mode='docker')

    assert not workspace.exists() and not builds_dir.exists()
    monkeypatch.setenv(switch, '0')  # Off, as Claude Code reads it: the build is on Vertex.
    assert _build_env('claude', source, tmp_path)['CLAUDE_CODE_USE_VERTEX'] == '1'


@pytest.mark.parametrize(
    'switch',
    [
        'CLAUDE_CODE_USE_CCR_V2',
        'CLAUDE_CODE_USE_COWORK_PLUGINS',
        'CLAUDE_CODE_USE_NATIVE_FILE_SEARCH',
        'CLAUDE_CODE_USE_POWERSHELL_TOOL',
    ],
)
def test_a_claude_build_runs_with_a_switch_that_picks_no_provider(
    switch: str, tmp_path: Path, source: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Claude Code 2.1.346 still called the Anthropic API with each of these on."""
    _install('claude', source, 'crash', tmp_path, monkeypatch)
    monkeypatch.setenv(switch, '1')

    assert 'ANTHROPIC_API_KEY' in _build_env('claude', source, tmp_path)


@pytest.mark.parametrize(
    'settings',
    [
        {
            'ANTHROPIC_BASE_URL': 'https://gateway.example/anthropic',
            'ANTHROPIC_AUTH_TOKEN': 'gw-' + 'Fake0Token1' * 4,
            'ANTHROPIC_CUSTOM_HEADERS': 'x-team: a',
            'NODE_EXTRA_CA_CERTS': '/nonexistent/ca.pem',
        },
        {
            'CLAUDE_CODE_USE_VERTEX': '1',
            'ANTHROPIC_VERTEX_PROJECT_ID': 'a-project',
            'CLOUD_ML_REGION': 'us-east5',
        },
    ],
    ids=['gateway', 'vertex'],
)
def test_a_claude_build_calls_what_the_host_settings_file_alone_names(
    settings: dict[str, str], tmp_path: Path, source: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A gateway or Vertex set only in the env of ``~/.claude/settings.json``, which the host's
    Claude Code applies over its environment."""
    _install('claude', source, 'crash', tmp_path, monkeypatch)
    monkeypatch.delenv('ANTHROPIC_API_KEY')
    (tmp_path / '.claude').mkdir()
    (tmp_path / '.claude/settings.json').write_text(json.dumps({'env': settings}))

    env = _build_env('claude', source, tmp_path)

    assert {name: env.get(name) for name in settings} == settings


def test_a_provider_switch_in_the_host_settings_file_stops_a_build(
    tmp_path: Path, source: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Claude Code applies its settings' env over its environment, a provider switch too."""
    _install('claude', source, 'crash', tmp_path, monkeypatch)
    (tmp_path / '.claude').mkdir()
    settings = {'env': {'CLAUDE_CODE_USE_BEDROCK': 'true'}}
    (tmp_path / '.claude/settings.json').write_text(json.dumps(settings))

    with pytest.raises(ValueError, match='CLAUDE_CODE_USE_BEDROCK is on'):
        build(str(source), 'claude', tmp_path / 'output', headless=True, mode='docker')
