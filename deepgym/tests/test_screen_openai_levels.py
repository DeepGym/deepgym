"""``deepgym screen`` with an OpenAI model that has no effort levels: it is asked without one, and
the report and the trace say so. With ``--effort`` the screen ends and says to leave that out."""

import json
from pathlib import Path

import pytest

from deepgym import DeepGym, load_environment
from deepgym.screen_effort import NoEffortLevelsError, removed_without_levels
from deepgym.screen_runner import make_runner
from deepgym.traces import load_trace
from tests.agents.test_openai_effort import NO_LEVELS
from tests.http_app import App, app_env
from tests.openai_solver import stand_in
from tests.sdk_stubs import FAKE_KEY
from tests.test_factory import _cli

PASSES = 'print(\'{"score":1.0,"passed":true}\')'


@pytest.fixture
def asked(bare_host: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[str | None]:
    """The effort of each request to a model that solves the task. ``gpt-x`` has no levels."""
    monkeypatch.chdir(bare_host)
    monkeypatch.setenv('OPENAI_API_KEY', FAKE_KEY)
    monkeypatch.setenv('DEEPGYM_TRACES_DIR', str(tmp_path / 'traces'))

    def refusal_of(body: dict) -> tuple[int, dict] | None:
        lacks = body['model'] == 'gpt-x' and body.get('reasoning')
        return (400, NO_LEVELS['openai']) if lacks else None

    return stand_in(monkeypatch, refusal_of)


def _screen(*options: str) -> int:
    asks = ('--agent', 'openai-completion', '--model', 'gpt-x', '--concurrency', '1')
    return _cli('screen', 'fizzbuzz', *asks, '--mode', 'local', '--allow-local-exec', *options)


def _traced_effort(trace_id: str | None) -> object:
    return load_trace(Path(f'traces/{trace_id}.jsonl')).provenance.agent.sampling['effort']


def test_the_model_is_asked_without_a_level_and_the_records_say_so(
    asked: list[str | None], capsys: pytest.CaptureFixture[str]
) -> None:
    code = _screen('--attempts', '3')

    _, row, _ = map(json.loads, Path('screen.jsonl').read_text(encoding='utf-8').splitlines())
    assert (code, row['band'], row['valid']) == (0, 'solved', 3)
    assert asked == ['ultra', None, None, None]
    for attempt in row['attempts']:
        assert (attempt['effort'], _traced_effort(attempt['trace_id'])) == (None, None)
    assert 'Difficulty, going by gpt-x: easy. ' in capsys.readouterr().out


def test_a_named_level_ends_the_screen_and_the_same_command_works_without_it(
    asked: list[str | None], capsys: pytest.CaptureFixture[str]
) -> None:
    outputs = ('--out', 'report.jsonl', '--keep', 'kept.txt')

    code = _screen('--attempts', '3', *outputs, '--effort', 'high')

    said = capsys.readouterr().err.splitlines()[-1]
    assert (code, said) == (2, 'Error: gpt-x has no effort levels. Leave --effort out')
    # The next attempt may begin before the end of the first one is seen.
    assert set(asked) == {'high'}
    assert not list(Path('traces').glob('*'))

    assert _screen('--attempts', '3', *outputs) == 0


def test_each_model_of_a_screen_is_asked_in_its_own_way(asked: list[str | None]) -> None:
    run_attempt = make_runner(DeepGym(mode='local'), 'openai-completion')
    env = load_environment('fizzbuzz')

    attempts = [run_attempt(env, model, 1) for model in ('gpt-x', 'gpt-y', 'gpt-x', 'gpt-y')]

    assert [attempt.effort for attempt in attempts] == [None, 'ultra', None, 'ultra']
    assert asked == ['ultra', None, 'ultra', None, 'ultra']


@pytest.mark.parametrize('error', [ValueError('Something else'), KeyboardInterrupt()])
def test_a_screen_that_ends_for_another_reason_keeps_its_report(
    error: BaseException, tmp_path: Path
) -> None:
    (report := tmp_path / 'screen.jsonl').touch()

    with pytest.raises(type(error)), removed_without_levels([report]):
        raise error

    assert report.exists()


def test_the_advice_is_given_also_if_the_report_is_gone(tmp_path: Path) -> None:
    with pytest.raises(NoEffortLevelsError), removed_without_levels([tmp_path / 'screen.jsonl']):
        raise NoEffortLevelsError('gpt-x')


def test_an_agent_of_a_session_does_the_same(asked: list[str | None], app: App) -> None:
    """The trace of a session begins before the model has refused a level."""
    env = app_env(app.url, final_verifier_code=PASSES)
    dg = DeepGym(mode='local')
    run_attempt = make_runner(dg, 'openai-tool')

    first, second = (run_attempt(env, 'gpt-x', number) for number in (1, 2))

    assert asked == ['ultra', None, None]
    assert (first.score, first.effort) == (second.score, second.effort) == (1, None)
    assert [_traced_effort(a.trace_id) for a in (first, second)] == ['maximum', None]
    with pytest.raises(NoEffortLevelsError):
        make_runner(dg, 'openai-tool', effort='high')(env, 'gpt-x', 1)
    assert asked[3:] == ['high']
