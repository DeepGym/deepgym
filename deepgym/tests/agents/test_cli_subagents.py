"""A Claude Code run that starts a subagent, replayed from recordings of the pinned release.

The recordings are in ``fixtures/claude/2.1.334/subagent``. ``PROVENANCE.md`` beside them
says how each was made and what it shows. The CLI runs a subagent in the background unless
the model's call asks for the foreground, and a run with a background subagent prints a
result for each of its turns.
"""

from __future__ import annotations

import pytest
from pydantic import JsonValue

from deepgym.agents.base import Budget, BudgetTracker, Usage
from deepgym.agents.cli_events import CliEvents
from tests.agents.test_cli import stream as fixture

MODEL = 'claude-opus-5-5'  # the model every recording asked for


def recording(name: str) -> list[dict[str, JsonValue]]:
    return fixture(f'claude/2.1.334/subagent/{name}')


def reader() -> CliEvents:
    return CliEvents('anthropic', BudgetTracker(Budget()), model=MODEL)


@pytest.mark.parametrize(
    'name,results,calls',
    [
        # The call did not say where the subagent runs. The CLI ran it in the background,
        # its notice started a second turn, and each turn printed a result. The usage in
        # the first result is below what the replies before it reported.
        pytest.param('background', 2, 4, id='background'),
        # The same, with the subagent still at work for six seconds after the first turn
        # ended. Both results are printed after it, with the same totals.
        pytest.param('slow', 2, 4, id='background, still at work when the first turn ends'),
        # The call asked for the foreground: one turn, one result, and the subagent's
        # reply is not in the stream.
        pytest.param('foreground', 1, 3, id='foreground'),
    ],
)
def test_a_run_with_a_subagent_completes_with_every_calls_usage(
    name: str, results: int, calls: int
) -> None:
    events, stream = reader(), recording(name)
    assert [event['type'] for event in stream].count('result') == results

    stops = [events.consume(event) for event in stream]

    assert stops == [None] * len(stream)
    assert events.finish(0, None) == 'completed'
    # The stand-in provider counted 10 input and 12 output tokens for every model call,
    # the subagent's included, and the CLI priced each at the same rate.
    assert events.tracker.usage == Usage(input_tokens=10 * calls, output_tokens=12 * calls)
    assert events.tracker.cost.usd == pytest.approx(0.00028 * calls)
    assert events.final_text == stream[-1]['result']


def test_a_results_totals_add_up_across_the_models_it_names() -> None:
    # Claude Code lists a session's calls by model. Every recorded run called one model, so
    # this adds a second one to a recorded result.
    *before, result = recording('foreground')
    events = reader()
    for event in before:
        events.consume(event)
    (totals,) = result['modelUsage'].values()
    other = totals | {
        'inputTokens': 5,
        'outputTokens': 7,
        'cacheReadInputTokens': 3,
        'cacheCreationInputTokens': 2,
    }

    assert events.consume(result | {'modelUsage': {MODEL: totals, 'another-model': other}}) is None
    assert events.tracker.usage == Usage(
        input_tokens=35, output_tokens=43, cache_read_tokens=3, cache_write_tokens=2
    )


def test_totals_below_what_the_replies_reported_are_refused() -> None:
    *before, result = recording('foreground')
    events = reader()
    for event in before:
        events.consume(event)
    (totals,) = result['modelUsage'].values()

    assert events.consume(result | {'modelUsage': {MODEL: totals | {'inputTokens': 1}}}) == 'error'
    assert 'below observed assistant usage' in events.error
    assert events.tracker.usage.input_tokens == 20  # what the two main-thread replies reported
