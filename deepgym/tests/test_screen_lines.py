"""What ``deepgym screen`` says at a terminal while its attempts run, and at its end: of those that
a limit cut off, and how hard its tasks are. A task's own line comes once all of its attempts have
ended, which can take many minutes."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from deepgym import screen_runner
from deepgym.process_groups import runs_here
from deepgym.screen import ScreenAttempt
from deepgym.screen_table import cut_off_line, difficulty_line
from tests.claude_answers import Event, answer, failed, given, own_claude, started
from tests.sdk_stubs import FAKE_KEY
from tests.test_factory import _cli
from tests.test_screen_own_claude import SOLVES, screen
from tests.test_screen_own_claude import host as host_fixture  # noqa: F401


@pytest.fixture
def host(host_fixture: Path) -> Path:  # noqa: F811
    """Its Claude Code solves the task."""
    own_claude(host_fixture, [*started(), *answer(SOLVES)])
    return host_fixture


def _at_a_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    """Somebody waits there. No fixture can say so: pytest puts another stderr in place after it."""
    monkeypatch.setattr(sys.stderr, 'isatty', lambda: True)


@pytest.mark.parametrize(
    ('events', 'came'),
    [
        (answer(SOLVES), 'score 1.0'),
        (answer(SOLVES[:40], 'max_tokens'), 'score 0.0 (output_limit)'),
        (failed('API Error: Connection dropped', 'server_error'), 'no verdict (provider_error)'),
    ],
    ids=['solved', 'cut-off', 'no-verdict'],
)
def test_whoever_waits_sees_each_attempt_end(
    events: list[Event],
    came: str,
    host: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _at_a_terminal(monkeypatch)
    own_claude(host, [*started(), *events])
    write, asked = sys.stderr.write, []

    def noted(text: str) -> int:
        if text.startswith('Attempt'):
            asked.append(len(given(host)))
        return write(text)

    monkeypatch.setattr(sys.stderr, 'write', noted)

    screen('fizzbuzz', '--attempts', '2', '--concurrency', '1')

    assert asked == [1, 2]  # each line once, before the next attempt starts
    out, err = capsys.readouterr()
    first, *ends = err.splitlines()[:3]
    assert first == 'Running 2 attempts with haiku on fizzbuzz. That can take many minutes.'
    for number, line in enumerate(ends, 1):
        said = f'Attempt {number} of 2 with haiku: {came} after '
        assert re.fullmatch(rf'{re.escape(said)}0:00:\d\d', line)
    assert out.startswith('fizzbuzz\t') and 'Attempt' not in out


@pytest.mark.parametrize(
    ('arguments', 'runs'),
    [
        (('fizzbuzz', '--attempts', '1'), '1 attempt with haiku on fizzbuzz'),
        (
            ('fizzbuzz', '--attempts', '2', '--gate', '--second-model', 'sonnet'),
            'up to 2 attempts each with haiku and sonnet on fizzbuzz',
        ),
        (
            ('fizzbuzz', 'reverse_string', '--attempts', '2', '--gate'),
            'up to 2 attempts with haiku on each of 2 tasks',
        ),
    ],
    ids=['one', 'two-models', 'two-tasks'],
)
def test_the_first_line_says_what_runs(
    arguments: tuple[str, ...],
    runs: str,
    host: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _at_a_terminal(monkeypatch)

    screen(*arguments)

    first, *rest = capsys.readouterr().err.splitlines()
    assert first == f'Running {runs}. That can take many minutes.'
    # Of several tasks each gets a line of its own when it ends.
    assert any(line.startswith('Attempt') for line in rest) == ('reverse_string' not in arguments)


def test_an_attempt_that_ctrl_c_has_ended_gets_no_line(
    host: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Its sandbox goes, and that looks like a fault."""

    def ended(*_: object) -> ScreenAttempt:
        runs_here.get().end()  # as Ctrl-C does
        return ScreenAttempt(trace_id='t', score=None, passed=None, reason='sandbox_error')

    monkeypatch.setattr(screen_runner, 'make_runner', lambda *_, **__: ended)
    _at_a_terminal(monkeypatch)

    screen('fizzbuzz', '--attempts', '1')

    assert 'Attempt' not in capsys.readouterr().err


def test_a_terminal_that_is_gone_costs_no_attempt(
    host: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _at_a_terminal(monkeypatch)

    def gone(_: str) -> int:
        raise OSError('Input/output error')

    monkeypatch.setattr(sys.stderr, 'write', gone)

    code, (row,), _ = screen('fizzbuzz', '--attempts', '2')

    assert (code, row['solved']) == (0, 2)


@pytest.mark.parametrize(
    ('gate', 'attempts'),
    [((), 4), (('--gate',), 4), (('--gate', '--second-model', 'sonnet'), 8)],
    ids=['screen', 'gate', 'gate-of-two-models'],
)
def test_the_end_tells_a_cut_answer_from_a_wrong_one(
    gate: tuple[str, ...], attempts: int, host: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    own_claude(host, [*started(), *answer(SOLVES[:40], 'max_tokens')])

    screen('fizzbuzz', 'reverse_string', '--attempts', '2', *gate)

    out, err = capsys.readouterr()
    *before, last = out.splitlines()
    assert err == '' and last == (
        "Cut off by a limit, such as the model's output limit, and counted as not solved: "
        f'{attempts} of {attempts} attempts'
    )
    assert not any(line.startswith('Cut off') for line in before)
    if not gate:  # What a gate shows is provisional.
        assert before[-1] == (
            'Difficulty, going by haiku: not measured because the model finished no answer. '
            'Try --effort high.'
        )


def test_only_attempts_with_a_failed_verdict_count_as_cut_off() -> None:
    ended = [(True, None), (True, True), (True, False), (False, False)]
    attempts = [{'truncated': truncated, 'passed': passed} for truncated, passed in ended]
    assert cut_off_line([{'attempts': attempts}]).endswith(': 1 of 4 attempts')


def _row(name: str, effort: str | None = 'max', login: str | None = None, **stopped: int) -> dict:
    """A task that was solved, or whose attempts the model *stopped* before an answer. *login* is
    why a login has no known cost."""
    band = 'out_of_reach' if stopped else 'solved'
    attempts = [{'effort': effort, 'unknown_cost_reason': login}] * 3
    return {
        **{'task_id': name, 'band': band, 'valid': 3},
        **{'policy_failures': stopped, 'attempts': attempts},
    }


CUT_OFF, SOLVED = _row('cut', output_limit=3), _row('solved')
NO_LEVEL = _row('cut', None, output_limit=3)
ON_A_LOGIN = _row('cut', None, 'a login has no price', output_limit=3)
REFUSED = _row('refused', refusal=3)


@pytest.mark.parametrize(
    ('rows', 'asked', 'end'),
    [
        ([CUT_OFF], {}, 'finished no answer. Try --effort high.'),
        ([CUT_OFF], {'agent': 'codex'}, 'finished no answer.'),
        ([CUT_OFF], {'effort': 'high'}, 'finished no answer.'),
        ([_row('cut', 'high', output_limit=3)], {}, 'finished no answer.'),
        ([_row('cut', 'medium', output_limit=3)], {}, 'finished no answer.'),
        ([NO_LEVEL], {'agent': 'openai-tool'}, 'finished no answer.'),
        ([NO_LEVEL], {'agent': 'anthropic-tool'}, 'finished no answer.'),
        ([NO_LEVEL], {'agent': 'claude-code'}, 'finished no answer.'),
        ([ON_A_LOGIN], {'agent': 'claude-code'}, 'finished no answer. Try --effort high.'),
        ([ON_A_LOGIN], {'agent': 'codex'}, 'finished no answer.'),
        ([CUT_OFF], {'agent': 'openai-tool'}, 'finished no answer. Try --effort high.'),
        ([REFUSED], {}, 'finished no answer.'),
        ([REFUSED, CUT_OFF], {}, 'finished no answer. Try --effort high.'),
        ([_row('both', refusal=2, output_limit=1)], {}, 'finished no answer. Try --effort high.'),
        ([SOLVED], {}, 'easy.'),
        ([SOLVED, CUT_OFF], {}, 'finished no answer: cut. Try --effort high.'),
    ],
    ids=[
        *('cut-off', 'codex', 'asked-already', 'its-highest', 'below-it', 'has-none'),
        *('has-none-either', 'claude-code-with-a-key', 'claude-code-on-a-login'),
        *('codex-on-a-login', 'openai', 'refused', 'one-refused', 'refused-too', 'solved'),
        'one-of-two',
    ],
)
def test_a_task_whose_answers_were_cut_off_gets_the_advice_to_ask_for_less(
    rows: list[dict], asked: dict[str, str], end: str
) -> None:
    line = difficulty_line(rows, 'opus', harbor=True, **asked)
    assert line.startswith(
        'Difficulty, going by opus' + (' at effort high: ' if 'effort' in asked else ': ')
    )
    assert line.endswith(f' {end}') and line.count('--effort') == end.count('--effort')


def test_codex_gets_no_such_advice(
    host: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Its CLI takes no level."""

    def cut_off(_: object, __: str, number: int) -> ScreenAttempt:
        return ScreenAttempt(trace_id=f't{number}', score=0.0, passed=False, reason='output_limit')

    monkeypatch.setattr(screen_runner, 'make_runner', lambda *_, **__: cut_off)
    monkeypatch.setattr('deepgym.DeepGym', lambda **_: SimpleNamespace(backend='e2b'))
    monkeypatch.setenv('CODEX_API_KEY', FAKE_KEY)
    Path('gyms.py').write_text('from tests.test_screen_host_login import ENV\n')
    where = ('--mode', 'e2b', '--host-relay', '--skip-start-state')

    code = _cli('screen', 'gyms.py:ENV', '--agent', 'codex', '--model', 'gpt-x', *where)

    (line,) = [text for text in capsys.readouterr().out.splitlines() if 'Difficulty' in text]
    assert code == 0 and line.endswith(' the model finished no answer.')
