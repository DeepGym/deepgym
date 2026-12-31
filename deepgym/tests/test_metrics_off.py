"""What you switched off in your own Claude Code or Codex, so that it sends its maker no metrics, is
off in the one that DeepGym starts."""

from __future__ import annotations

import json
import os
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
        'DISABLE_ERROR_REPORTING': 'true',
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


def _asked(source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """What a build tells Codex about metrics."""
    _install('codex', source, 'crash', tmp_path, monkeypatch)

    _build_env('codex', source, tmp_path)

    argv = json.loads((tmp_path / 'output/argv.json').read_text())
    given_at = [at for at, arg in enumerate(argv) if arg.startswith(('analytics', 'otel'))]
    assert all(argv[at - 1] == '-c' and at < argv.index('--') for at in given_at)
    return [argv[at] for at in given_at]


@pytest.mark.parametrize(
    ('config', 'options'),
    [
        (None, []),
        ('[analytics]\nenabled = true\n[otel]\nmetrics_exporter = "statsig"\n', []),
        ('[analytics]\nenabled = false\n', ['analytics.enabled=false']),
        ('[otel]\nmetrics_exporter = "none"\n', ['otel.metrics_exporter="none"']),
        # The user's own collector gets them, and OpenAI doesn't.
        (
            '[otel.metrics_exporter.otlp-http]\nendpoint = "http://127.0.0.1:4318/v1/metrics"\n'
            'protocol = "binary"\n',
            ['otel.metrics_exporter="none"'],
        ),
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
    if config is not None:
        (tmp_path / '.codex').mkdir()
        (tmp_path / '.codex/config.toml').write_text(config)

    assert _asked(source, tmp_path, monkeypatch) == options


def test_a_build_with_codex_whose_home_is_elsewhere(
    tmp_path: Path, source: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / 'codex-home').mkdir()
    (tmp_path / 'codex-home/config.toml').write_text('[analytics]\nenabled = false\n')
    monkeypatch.setenv('CODEX_HOME', str(tmp_path / 'codex-home'))

    assert _asked(source, tmp_path, monkeypatch) == ['analytics.enabled=false']


@pytest.mark.skipif(os.geteuid() == 0, reason='root reads any file')
def test_a_build_with_codex_whose_config_cannot_be_opened(
    tmp_path: Path, source: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / '.codex').mkdir()
    (tmp_path / '.codex/config.toml').write_text('[analytics]\nenabled = true\n')
    (tmp_path / '.codex/config.toml').chmod(0)

    assert _asked(source, tmp_path, monkeypatch) == ['analytics.enabled=false']
