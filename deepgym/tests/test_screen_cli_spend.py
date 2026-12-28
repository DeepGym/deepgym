"""`deepgym screen` runs attempts at once, shows what they cost and stops at a spend limit.

The real SDK answers over an in-memory transport: no provider is called and no key is read.
"""

import json
import sys
import threading
from contextlib import nullcontext
from pathlib import Path

import pytest

from deepgym import load_environment
from deepgym.cli import main
from deepgym.models import Environment
from deepgym.screen import ScreenAttempt
from deepgym.screen_batch import Spend
from deepgym.screen_table import cost_lines, task_line
from tests.agents.test_api import _install
from tests.sdk_stubs import install, openai_sse

WAIT = 30  # seconds before a test gives up on requests that should be in flight together
RATES = {
    'input_per_million': 3.0,
    'output_per_million': 15.0,
    'cache_read_per_million': 0.3,
    'cache_write_per_million': 3.75,
    'source': 'test rates',
}
REPLY_COST = (10 * 3 + 5 * 15) / 1_000_000  # each stubbed reply reports 10 input, 5 output tokens
STREAM = {'content-type': 'text/event-stream'}


@pytest.fixture(autouse=True)
def in_a_temporary_folder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('DEEPGYM_TRACES_DIR', str(tmp_path / 'traces'))
    monkeypatch.setattr('deepgym.registry._get_cache_dir', lambda: tmp_path / 'cache')
    Path('prices.json').write_text(json.dumps({'fake-model': RATES, 'unused-model': RATES}))


def solution() -> bytes:
    """A streamed reply that solves coin_change."""
    return openai_sse(load_environment('coin_change').reference_solution)


def screen(monkeypatch: pytest.MonkeyPatch, *arguments: str, code: int = 0) -> list[dict]:
    """Run ``deepgym screen`` with *arguments* on this machine, which ends with exit *code*;
    return the report's records."""
    command = ['deepgym', 'screen', '--mode', 'local', '--allow-local-exec']
    monkeypatch.setattr(sys, 'argv', [*command, '--model', 'fake-model', *arguments])
    with pytest.raises(SystemExit, match=str(code)) if code else nullcontext():
        main()
    return [json.loads(line) for line in Path('screen.jsonl').read_text().splitlines()]


def test_screen_has_as_many_requests_in_flight_as_its_concurrency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reply = solution()
    together = threading.Barrier(3)

    def respond(httpx, index):
        together.wait(timeout=WAIT)  # returns once three requests wait for their reply
        return httpx.Response(200, headers=STREAM, content=reply)

    _install(monkeypatch, 'openai', respond)

    header, row, _ = screen(monkeypatch, 'coin_change', '--attempts', '3', '--concurrency', '3')

    assert header['concurrency'] == 3
    assert (row['valid'], row['pass_rate']) == (3, 1)


def test_screen_shows_what_each_attempt_cost_and_the_total(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    install(monkeypatch, 'openai', 200, solution())
    header, row, summary = screen(
        monkeypatch, 'coin_change', '--attempts', '2', '--prices', 'prices.json'
    )

    assert header['schema_version'] == 4
    assert header['prices'] == {'fake-model': RATES}  # the rates the costs below come from
    assert [attempt['cost_usd'] for attempt in row['attempts']] == [pytest.approx(REPLY_COST)] * 2
    assert summary == {
        'type': 'summary',
        'attempts': 2,
        'cost_usd': pytest.approx(2 * REPLY_COST),
        'known_cost_usd': pytest.approx(2 * REPLY_COST),
        'unknown_cost_attempts': 0,
        'unknown_cost_reasons': [],
        'not_run': 0,
        'limit_reached_at_usd': None,
        'policy_failures': {},
        'truncated': 0,
    }
    shown = capsys.readouterr().out
    assert '\tcosts=$0.000105,$0.000105\n' in shown
    assert 'Total cost: $0.00021 (attempts: 2)\n' in shown


def test_screen_without_list_prices_shows_the_cost_as_unknown(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    install(monkeypatch, 'openai', 200, solution())

    header, row, summary = screen(monkeypatch, 'coin_change', '--attempts', '2')

    assert (header['prices'], header['max_spend_usd'], header['concurrency']) == (None, None, 10)
    assert [attempt['cost_usd'] for attempt in row['attempts']] == [None, None]
    assert (summary['cost_usd'], summary['unknown_cost_attempts']) == (None, 2)
    shown = capsys.readouterr().out
    assert 'Total cost: unknown (attempts: 2, no --prices file)\n' in shown
    assert '$' not in shown and 'costs=' not in shown


def test_screen_shows_an_unknown_total_when_one_attempt_has_no_known_cost(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    reply = solution()

    def respond(httpx, index):
        if index == 0:
            return httpx.Response(500, json={'error': {'message': 'x'}})
        return httpx.Response(200, headers=STREAM, content=reply)

    _install(monkeypatch, 'openai', respond)

    _, row, summary = screen(
        monkeypatch,
        *('coin_change', '--attempts', '2', '--min-valid', '1'),
        *('--concurrency', '1', '--prices', 'prices.json'),
    )

    assert [attempt['cost_usd'] for attempt in row['attempts']] == [None, pytest.approx(REPLY_COST)]
    assert summary['cost_usd'] is None  # the failed request may have been billed
    assert summary['known_cost_usd'] == pytest.approx(REPLY_COST)
    shown = capsys.readouterr().out
    assert '\tcosts=unknown,$0.000105\n' in shown
    assert (
        'Total cost: unknown (attempts: 2, without a known cost: 1, the others: $0.000105)\n'
        in shown
    )


def test_screen_stops_starting_attempts_at_its_spend_limit(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    requests = install(monkeypatch, 'openai', 200, solution())

    header, first, second, summary = screen(
        monkeypatch,
        *('coin_change', 'two_sum', '--attempts', '2', '--min-valid', '1'),
        *('--concurrency', '1', '--prices', 'prices.json', '--max-spend', '0.0002'),
    )

    assert header['max_spend_usd'] == 0.0002
    assert (first['task_id'], first['attempted'], first['not_run']) == ('coin_change', 2, [])
    assert (second['task_id'], second['attempted'], second['band']) == ('two_sum', 0, 'unmeasured')
    assert second['not_run'] == [
        {'model': 'fake-model', 'number': number, 'reason': 'not run (spend limit)'}
        for number in (1, 2)
    ]
    assert len(requests) == 2  # the second reply took the spend past the limit
    assert (summary['attempts'], summary['not_run']) == (2, 2)
    assert summary['limit_reached_at_usd'] == pytest.approx(2 * REPLY_COST)
    shown = capsys.readouterr().out
    assert '\t2 not run (spend limit)\n' in shown
    assert 'Not run (spend limit): 2 (the limit of $0.0002 was reached at $0.00021)\n' in shown


def test_screen_stops_at_an_attempt_of_unknown_cost_under_a_spend_limit(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    requests = install(monkeypatch, 'openai', 500, b'{"error": {"message": "x"}}')

    _, row, summary = screen(
        monkeypatch,
        *('coin_change', '--attempts', '3', '--min-valid', '1'),
        *('--concurrency', '1', '--prices', 'prices.json', '--max-spend', '5'),
        code=2,
    )

    assert len(requests) == 1
    assert [entry['number'] for entry in row['not_run']] == [2, 3]
    assert (summary['cost_usd'], summary['unknown_cost_attempts']) == (None, 1)
    assert summary['not_run'] == 2
    assert (
        'Not run (spend limit): 2 (an attempt has no known cost, so the limit of $5.00 '
        'could not be checked)\n'
    ) in capsys.readouterr().out


PRICED = ('--prices', 'prices.json')
NOT_AN_AMOUNT = 'a spend limit must be a finite amount above 0'


def test_a_screen_that_stops_early_still_shows_what_it_cost(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    reply = solution()

    def respond(httpx, index):
        if index == 1:
            raise KeyboardInterrupt  # stopped during the second of two attempts
        return httpx.Response(200, headers=STREAM, content=reply)

    _install(monkeypatch, 'openai', respond)

    with pytest.raises(SystemExit) as stopped:
        screen(monkeypatch, 'coin_change', '--attempts', '2', '--concurrency', '1', *PRICED)

    assert stopped.value.code == 130
    report = Path('screen.jsonl').read_text().splitlines()
    assert [json.loads(line)['type'] for line in report] == ['header']  # no row, no summary
    # The request that was cut may have been billed: the total is not the first attempt's cost.
    assert capsys.readouterr().out == (
        'Total cost: unknown (attempts: 2, without a known cost: 1, the others: $0.000105)\n'
    )


@pytest.mark.parametrize(
    ('arguments', 'problem'),
    [
        (('--concurrency', '0'), '--concurrency must be at least 1'),
        (('--max-spend', '5'), '--max-spend needs --prices'),
        ((*PRICED, '--max-spend', '0'), NOT_AN_AMOUNT),
        ((*PRICED, '--max-spend', 'inf'), NOT_AN_AMOUNT),
        ((*PRICED, '--max-spend', 'nan'), NOT_AN_AMOUNT),
        ((*PRICED, '--gate', '--second-model', 'unlisted'), 'prices.json lists no prices for'),
    ],
)
def test_screen_refuses_a_setting_it_cannot_honour_before_any_attempt(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    arguments: tuple[str, ...],
    problem: str,
) -> None:
    requests = install(monkeypatch, 'openai', 200, solution())

    with pytest.raises(SystemExit) as stopped:
        screen(monkeypatch, 'coin_change', *arguments)

    assert stopped.value.code == 2
    assert f'Error: {problem}' in capsys.readouterr().err
    assert requests == [] and not Path('screen.jsonl').exists()


def test_screen_names_no_other_cost_when_no_attempt_has_a_known_cost(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    install(monkeypatch, 'openai', 500, b'{"error": {"message": "x"}}')

    screen(monkeypatch, 'coin_change', '--attempts', '3', '--min-valid', '1', *PRICED, code=2)

    # No attempt has a known cost, so there are no others to cost $0.00.
    assert 'Total cost: unknown (attempts: 3, without a known cost: 3)\n' in capsys.readouterr().out


def test_the_spend_limit_line_says_where_the_limit_was_reached_and_the_total() -> None:
    env, spend = Environment(task='a', verifier_code='return 1.0'), Spend(0.25)
    started, release = threading.Event(), threading.Event()

    def costs(cost: float, *, wait: bool = False):
        def attempt(env: Environment, model: str, number: int) -> ScreenAttempt:
            started.set()
            assert not wait or release.wait(WAIT)  # still running when the limit is reached
            return ScreenAttempt(trace_id=str(number), score=1.0, passed=True, cost_usd=cost)

        return attempt

    running = threading.Thread(target=spend.run, args=(costs(0.2, wait=True), env, 'm', 1))
    running.start()
    assert started.wait(WAIT)
    spend.run(costs(0.3), env, 'm', 2)
    assert spend.run(costs(0.1), env, 'm', 3) is None  # 0.3 has reached the limit
    release.set()
    running.join(WAIT)
    assert spend.run(costs(0.1), env, 'm', 4) is None

    assert cost_lines(spend.summary(), priced=True, max_spend=0.25) == [
        'Total cost: $0.50 (attempts: 2)',
        'Not run (spend limit): 2 (the limit of $0.25 was reached at $0.30; with the attempts '
        'that were running, the total is $0.50)',
    ]


def test_a_cost_the_harness_reported_shows_without_list_prices() -> None:
    # Claude Code reports its own total, which its trace keeps, with or without --prices.
    attempt = {'cost_usd': 0.4}
    row = {'task_id': 't', 'band': 'solved', 'valid': 1, 'no_verdict': 0, 'pass_rate': 1.0}
    row |= {'reward_variance': 0.0, 'attempts': [attempt], 'not_run': []}
    row |= {'policy_failures': {}, 'truncated': 0, 'start_state': None}
    summary = Spend().summary() | {'attempts': 1, 'cost_usd': 0.4, 'known_cost_usd': 0.4}

    assert task_line(row, priced=False).endswith('\tcosts=$0.40')
    assert cost_lines(summary, priced=False, max_spend=None) == ['Total cost: $0.40 (attempts: 1)']
    summary |= {'attempts': 2, 'cost_usd': None, 'unknown_cost_attempts': 1}
    assert cost_lines(summary, priced=False, max_spend=None) == [
        'Total cost: unknown (attempts: 2, without a known cost: 1, the others: $0.40)'
    ]
