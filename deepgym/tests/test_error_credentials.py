"""A credential that an error repeats is not kept: not in a QA report, a result, a log, or what a
command stores and prints."""

from __future__ import annotations

import asyncio
import sys
import types
from collections.abc import Callable
from contextlib import AbstractContextManager
from pathlib import Path

import pytest

from deepgym import cli
from deepgym.adversarial import AdversarialTester, claude_message
from deepgym.async_core import AsyncDeepGym
from deepgym.core import DeepGym, _suite_entry
from deepgym.exceptions import ActionError, DeepGymError, SandboxDiedError, SandboxError
from deepgym.factory import builder_gate
from deepgym.factory.builder_preview import preview_channel, request_preview
from deepgym.factory.check import check_env
from deepgym.factory.scaffold import scaffold
from deepgym.harbor.outcomes import setup_zero
from deepgym.models import Environment, MultiTurnEnvironment, RunResult
from deepgym.qa import run_qa
from deepgym.qa.checks import replay_episode
from deepgym.qa.outage import QAClient
from deepgym.qa.report import QACheck, QAReport, format_checks, format_table, write_report
from deepgym.rl_exploit_discovery import RLExploitDiscovery
from deepgym.rubric import ContextOverflowError, RubricReward
from deepgym.sandbox import error_result, policy_sandbox_failure
from deepgym.scanners import finding_labels, scan_traces
from deepgym.session import LocalBackend
from deepgym.traces import AgentMeta
from tests.e2b_image_support import Template
from tests.harbor_grade_support import (  # noqa: F401
    E2B,
    check_command,
    check_logs,
    e2b_fixture,
    stub_registry,
)
from tests.repeated_credentials import Repeated, repeated_fixture  # noqa: F401
from tests.single_turn_support import single_turn
from tests.test_harbor import HELLO
from tests.test_rubric import RUBRIC, TASK, raising
from tests.test_scanners import Broken, _bash

_EPISODE = MultiTurnEnvironment(task='t', final_verifier_code='return 1.0\n')


@pytest.fixture
def failing_dg(
    repeated: Repeated,
    local_dg: DeepGym,
    monkeypatch: pytest.MonkeyPatch,
) -> DeepGym:
    """A client whose every run and episode raises the error."""

    def fail(*args: object, **kwargs: object) -> RunResult:
        raise SandboxError(repeated.said)

    monkeypatch.setattr(local_dg, 'run', fail)
    monkeypatch.setattr(local_dg, 'run_episode', fail)
    return local_dg


def _raises(error: Exception) -> Callable[..., object]:
    def fail(*args: object, **kwargs: object) -> object:
        raise error

    return fail


# --- QA --------------------------------------------------------------------------------


@pytest.mark.parametrize('error', [SandboxError, RuntimeError], ids=['ours', 'unexpected'])
def test_a_qa_report(
    repeated: Repeated,
    error: type[Exception],
    local_dg: DeepGym,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'qa'))
    monkeypatch.setattr(local_dg, 'run', _raises(error(repeated.said)))

    report = run_qa(HELLO, local_dg)

    assert report.status == 'inconclusive'
    for shown in (write_report(report).read_text(), format_table([report]), caplog.text):
        assert repeated.hidden_in(shown)
    if error is RuntimeError:  # its reason is its own first line
        reference = next(check for check in report.checks if check.name == 'reference_passes')
        assert repeated.hidden_in(reference.reason)
        assert reference.reason.startswith(f'Unexpected error: {repeated.said[:12]}')


def test_a_check_whatever_wrote_it(repeated: Repeated) -> None:
    details = f'why: {repeated.said}'
    holds = QACheck(name='a', status='inconclusive', details=details, reason=repeated.said)
    plain = QACheck(name='b', status='fail', details='score 0.50: got 4', score=0.5)

    same, kept = QAReport.from_run('gym', [plain, holds]).checks

    assert repeated.hidden_in(kept.details) and repeated.hidden_in(kept.reason)
    assert kept.details.startswith('why: ') and (kept.name, kept.status) == ('a', holds.status)
    assert same == plain


def test_the_checks_that_a_build_adds(
    repeated: Repeated, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    passed = QAReport.from_run('gym', [QACheck(name='empty_fails', status='pass', details='0')])
    added = QACheck(name='mutants_killed', status='inconclusive', details=repeated.said)
    monkeypatch.setattr(builder_gate, 'run_qa', lambda *args: passed)
    monkeypatch.setattr(builder_gate, 'reference_mutation_check', lambda env, dg: added)

    report = builder_gate.gate_build(
        scaffold('gym', 'function', tmp_path / 'envs'), 'local', tmp_path / 'SOURCE.md'
    )

    assert repeated.hidden_in(next(c.details for c in report.checks if c.name == added.name))
    assert {'empty_fails', 'build_evidence'} < {check.name for check in report.checks}


def test_the_answer_to_an_agents_preview(
    repeated: Repeated, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gym = scaffold('gym', 'function', tmp_path / 'envs')
    failed = _raises(ValueError(repeated.said))
    monkeypatch.setattr('deepgym.factory.builder_preview.gate_build', failed)

    with preview_channel(tmp_path, 'docker') as channel, pytest.raises(ValueError) as said:
        request_preview(Path(channel), gym, 'docker')

    assert repeated.hidden_in(str(said.value))


# --- results and the log ---------------------------------------------------------------


def test_a_result(repeated: Repeated, failing_dg: DeepGym) -> None:
    raised = RuntimeError(repeated.said)
    too_long = ContextOverflowError(repeated.said, accepts=lambda message: True)
    died = policy_sandbox_failure(SandboxDiedError(repeated.said))
    not_set_up = setup_zero(ActionError(repeated.said), 'restore')
    texts = {
        'a run that raised': error_result(raised).output,
        'a sandbox that died': died.verifier_result.details,
        'a grader that was not set up': not_set_up.verifier_result.details,
        'an episode of QA': replay_episode(_EPISODE, [], failing_dg)[1].output,
    }
    for judge, error in (('that failed', raised), ('without room', too_long)):
        reward = RubricReward(TASK, RUBRIC, raising(error))
        texts[f'a judge {judge}'] = reward.grade('an answer').output

    assert [name for name, text in texts.items() if not repeated.hidden_in(text)] == []


def test_a_batch(
    repeated: Repeated,
    failing_dg: DeepGym,
    sorting_env: Environment,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    batch = failing_dg.run_batch(sorting_env, ['x'])
    assert repeated.hidden_in(batch.results[0].output) and repeated.hidden_in(caplog.text)

    caplog.clear()
    dg = AsyncDeepGym(mode='local')
    monkeypatch.setattr(dg, 'run', _raises(SandboxError(repeated.said)))
    batch = asyncio.run(dg.run_batch(sorting_env, ['x']))
    assert repeated.hidden_in(batch.results[0].output) and repeated.hidden_in(caplog.text)

    caplog.clear()
    assert repeated.hidden_in(_suite_entry('gym', SandboxError(repeated.said)).output)
    assert repeated.hidden_in(caplog.text)


def test_a_models_answer(
    repeated: Repeated,
    failing_dg: DeepGym,
    sorting_env: Environment,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _, result = single_turn(failing_dg, sorting_env, 'an answer')

    assert repeated.hidden_in(result.output) and repeated.hidden_in(caplog.text)


@pytest.mark.parametrize(
    'opened',
    [lambda dg: dg.session(_EPISODE), lambda dg: dg.trace(_EPISODE, AgentMeta(name='a'))],
    ids=['session', 'trace'],
)
def test_the_log_of_a_sandbox_that_was_not_deleted(
    repeated: Repeated,
    opened: Callable[[DeepGym], AbstractContextManager[object]],
    local_dg: DeepGym,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv('DEEPGYM_TRACES_DIR', str(tmp_path / 'traces'))
    with pytest.raises(ConnectionError), opened(local_dg):
        monkeypatch.setattr(LocalBackend, 'close', _raises(SandboxError('Not deleted')))
        raise ConnectionError(repeated.said)

    assert repeated.hidden_in(caplog.text) and 'SandboxError: Not deleted' in caplog.text


# --- commands --------------------------------------------------------------------------


def test_an_audit(repeated: Repeated, failing_dg: DeepGym, sorting_env: Environment) -> None:
    (attack,) = AdversarialTester(failing_dg).test(sorting_env, strategies=['empty']).results
    assert attack.inconclusive and repeated.hidden_in(attack.details)

    client = types.SimpleNamespace(
        messages=types.SimpleNamespace(stream=_raises(RuntimeError(repeated.said)))
    )
    with pytest.raises(DeepGymError) as failed:
        claude_message(client, 'a-model', 'a prompt')
    assert repeated.hidden_in(str(failed.value))


def test_the_search_for_exploits(
    repeated: Repeated,
    failing_dg: DeepGym,
    sorting_env: Environment,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level('DEBUG', logger='deepgym.rl_exploit_discovery'):
        RLExploitDiscovery(failing_dg, api_key='k')._score_candidates(
            sorting_env, ['x'], QAClient(failing_dg)
        )

    assert repeated.hidden_in(caplog.text)


def test_a_check_of_a_harbor_task(
    e2b: E2B,
    repeated: Repeated,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    Template.failure = sys.modules['e2b'].BuildException(repeated.said)

    assert check_command(monkeypatch, tmp_path) == 1

    assert repeated.hidden_in(capsys.readouterr().out)
    assert repeated.hidden_in((check_logs(tmp_path) / 'build.log').read_text())


def test_a_check_of_a_folder(repeated: Repeated, failing_dg: DeepGym, tmp_path: Path) -> None:
    printed = format_checks(check_env(scaffold('gym', 'function', tmp_path), failing_dg))

    assert 'result: INCONCLUSIVE' in printed and repeated.hidden_in(printed)


def test_a_scan(repeated: Repeated) -> None:
    scanner = Broken()
    scanner.scan = _raises(RuntimeError(repeated.said))

    report = scan_traces([_bash('ls')], [scanner])

    assert repeated.hidden_in(report.errors[0].error)
    assert repeated.hidden_in(finding_labels(report)[0].comment)


def test_the_last_line_of_a_command(
    repeated: Repeated, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(cli._COMMANDS, 'list', _raises(RuntimeError(repeated.said)))
    monkeypatch.setattr(sys, 'argv', ['deepgym', 'list'])

    with pytest.raises(SystemExit) as ended:
        cli.main()

    said = capsys.readouterr().err
    assert ended.value.code == 1 and said.startswith('Error: ') and repeated.hidden_in(said)
