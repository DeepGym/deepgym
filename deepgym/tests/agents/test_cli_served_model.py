"""The model Codex says answered each call: its log, replayed from the pinned release.

``served-model.log`` in that release's fixtures holds what it logged on a completed run with a
stand-in provider that named the requested model in its ``openai-model`` header. The
``PROVENANCE.md`` beside it says how it was made.
"""

from __future__ import annotations

from typing import cast

import pytest

from deepgym.agents.base import Budget
from deepgym.agents.cli import CodexAgent
from deepgym.agents.versions import SUPPORTED_CLIS
from deepgym.cli_codex_log import served_by_codex
from deepgym.models import Observation, RunResult
from deepgym.screen_attempt import ScreenAttempt
from deepgym.session import Session
from tests.agents.test_cli import FIXTURES, PRICES, RecordingSession

RELEASE = f'codex/{SUPPORTED_CLIS["openai"].version}'
LOG = (FIXTURES / RELEASE / 'served-model.log').read_text()
STREAM = (FIXTURES / RELEASE / 'stream.jsonl').read_text()
MODEL = 'gpt-6.3-astra'


def run(output: str) -> tuple[str | None, ...]:
    """Replay the recorded run with *output* as the CLI's text, and return served_models."""
    agent = CodexAgent(
        model=MODEL, api_key='secret-fixture', allow_model_credentials=True, prices=PRICES
    )
    session = RecordingSession(f'{RELEASE}/stream', output=output)
    result = agent.run(
        cast(Session, session), Observation(content='', step=0), task='t', budget=Budget()
    )
    assert result.termination_reason == 'completed'
    return result.served_models


def test_the_log_names_the_model_of_each_call() -> None:
    assert served_by_codex(LOG, MODEL) == [MODEL, MODEL]  # two model calls in the run
    assert served_by_codex(LOG, 'GPT-6.3-Astra') == [MODEL, MODEL]  # Codex's case rule
    assert served_by_codex(LOG, 'gpt-6-astra') == []


def test_a_codex_run_records_the_model_its_log_names() -> None:
    served = run(STREAM + LOG)  # the CLI's events and its log share one output
    assert served == (MODEL, MODEL)
    result = RunResult(
        score=1, passed=True, output='', stderr='', exit_code=0, execution_time_ms=0,
        sandbox_id='fake',
    )  # fmt: skip
    row = ScreenAttempt.from_result(result, 'trace', requested_model=MODEL, served_models=served)
    assert (row.model_identity, row.score) == ('matched', 1)
    assert run(STREAM) == ()  # a provider that sends no header: unreported, as before


@pytest.mark.parametrize('maximum_effort', [True, False])
def test_the_models_commands_do_not_get_the_log_setting(maximum_effort: bool) -> None:
    argv = CodexAgent(model=MODEL, maximum_effort=maximum_effort)._argv('t', Budget())
    excluded = ('--config', 'shell_environment_policy.exclude=["RUST_LOG"]')
    assert excluded in zip(argv, argv[1:])
    assert argv.index('--') > argv.index(excluded[1])


def test_only_codex_own_log_line_counts() -> None:
    line = next(line for line in LOG.splitlines() if 'server reported' in line)
    stamp, _, rest = line.partition('  INFO ')
    forged = [
        line.replace(MODEL, 'gpt-other'),  # another model never gets this line
        f'{{"type":"item.completed","item":{{"text":"{line}"}}}}',  # inside an event
        f'echo {line}',
        f'{stamp} WARN {rest}',
        f'{line} extra',
    ]
    assert served_by_codex('\n'.join(forged), MODEL) == []
