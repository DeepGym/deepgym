"""What you switched off in your own Claude Code or Codex, so that it sends its maker no metrics, is
off in the one that DeepGym starts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests import second_ai_stand_in, test_builder
from tests.claude_answers import answer, given, own_claude, started
from tests.second_ai_stand_in import StandIn, qa
from tests.test_answer_inputs import gym as gym_fixture  # noqa: F401
from tests.test_builder import _install
from tests.test_builder_homes import _build_env
from tests.test_screen_own_claude import SOLVES, screen
from tests.test_screen_own_claude import host as own_host  # noqa: F401

pytestmark = test_builder.pytestmark  # The host's CLI homes are the test's, as there.
source = test_builder.source  # The same fixtures, bound here so pytest finds them by name.
claude, gym = second_ai_stand_in.claude, second_ai_stand_in.gym

_SWITCHES = (
    'CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC',
    'DISABLE_ERROR_REPORTING',
    'DISABLE_TELEMETRY',
    'DO_NOT_TRACK',
)


@pytest.fixture
def switched_off(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """The switches as your Claude Code reads them: two are set in your terminal, and your settings
    turn one of these and set the others, beside a variable that is theirs alone."""
    monkeypatch.setenv('DISABLE_TELEMETRY', '1')
    monkeypatch.setenv('DO_NOT_TRACK', '0')
    set_there = {
        'CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC': '1',
        'DISABLE_ERROR_REPORTING': '1',
        'DO_NOT_TRACK': '1',
    }
    (tmp_path / '.claude').mkdir()
    settings = {'env': {**set_there, 'OF_MY_OWN': '1'}, 'model': 'opus'}
    (tmp_path / '.claude/settings.json').write_text(json.dumps(settings))
    return {'DISABLE_TELEMETRY': '1', **set_there}


def _found(env: dict[str, str]) -> dict[str, str]:
    return {name: env[name] for name in (*_SWITCHES, 'OF_MY_OWN') if name in env}


@pytest.mark.parametrize('headless', [True, False])
def test_a_build_with_claude_code(
    headless: bool,
    switched_off: dict[str, str],
    tmp_path: Path,
    source: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install('claude', source, 'crash', tmp_path, monkeypatch)

    assert _found(_build_env('claude', source, tmp_path, headless)) == switched_off


def test_a_build_with_claude_code_if_nothing_is_switched_off(
    tmp_path: Path, source: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install('claude', source, 'crash', tmp_path, monkeypatch)

    assert _found(_build_env('claude', source, tmp_path)) == {}


def test_a_screen_with_your_claude_code(
    switched_off: dict[str, str],
    own_host: Path,  # noqa: F811
) -> None:
    own_claude(own_host, [*started(), *answer(SOLVES)])

    screen('fizzbuzz', '--attempts', '1')

    (run,) = given(own_host)
    assert _found(run['env']) == switched_off


def test_the_second_ai(
    switched_off: dict[str, str], gym: Path, claude: StandIn, capsys: pytest.CaptureFixture[str]
) -> None:
    qa(gym, capsys, '--second-ai', 'claude')

    assert _found(claude.saw()[1]) == switched_off


@pytest.mark.parametrize(
    ('config', 'options'),
    [
        (None, []),
        ('[analytics]\nenabled = true\n[otel]\nmetrics_exporter = "statsig"\n', []),
        ('[analytics]\nenabled = false\n', ['analytics.enabled=false']),
        ('[otel]\nmetrics_exporter = "none"\n', ['otel.metrics_exporter="none"']),
        ('model = \n', ['analytics.enabled=false']),  # Nobody can tell what it says.
    ],
)
def test_a_build_with_codex(
    config: str | None,
    options: list[str],
    tmp_path: Path,
    source: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install('codex', source, 'crash', tmp_path, monkeypatch)
    if config is not None:
        (tmp_path / '.codex').mkdir()
        (tmp_path / '.codex/config.toml').write_text(config)

    _build_env('codex', source, tmp_path)

    argv = json.loads((tmp_path / 'output/argv.json').read_text())
    given_at = [at for at, arg in enumerate(argv) if arg.startswith(('analytics', 'otel'))]
    assert [argv[at] for at in given_at] == options
    assert all(argv[at - 1] == '-c' and at < argv.index('--') for at in given_at)
