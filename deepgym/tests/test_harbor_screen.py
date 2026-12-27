"""Harbor screens check policy before opening a sandbox or calling a provider."""

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import pytest

from deepgym import cli_screen
from deepgym.exceptions import IncompatibleTaskError
from deepgym.sandboxes import ExecResult, SandboxTimeoutError
from deepgym.traces import load_trace, traces_dir
from tests.harbor_cli_support import StandIn, _task, cli_service  # noqa: F401
from tests.test_harbor_isolation import _PASS, _RUN_TESTS, _box
from tests.test_sandboxes import FakeSandbox


def _screen(root: Path, mode: str, *flags: str) -> argparse.Namespace:
    _task(root / 'task')
    parser = argparse.ArgumentParser()
    cli_screen.add_arguments(parser)
    return parser.parse_args(
        [
            str(root / 'task'),
            '--agent',
            'codex',
            '--model',
            'fixture-model',
            '--attempts',
            '1',
            '--mode',
            mode,
            *flags,
            '--out',
            str(root / 'report.jsonl'),
        ]
    )


def _hangs() -> FakeSandbox:
    """A grader whose tests/test.sh does not finish in its time."""
    box = _box(_PASS, blocked=False)
    run = box.exec

    def exec_(command: str, **kwargs: object) -> ExecResult:
        if _RUN_TESTS in command:
            raise SandboxTimeoutError('test command timed out')
        return run(command, **kwargs)

    box.exec = exec_
    return box


@pytest.mark.parametrize(
    ('mode', 'flag', 'strict', 'reason'),
    [
        ('daytona', '--host-relay', False, 'daytona'),
        ('e2b', '--allow-model-credentials', False, '--host-relay'),
        ('modal', '--host-relay', True, 'Strict Harbor.*Modal'),
    ],
)
def test_refuse_harbor_screen_before_start(
    service: StandIn,
    tmp_path: Path,
    keys: None,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    flag: str,
    strict: bool,
    reason: str,
) -> None:
    if strict:
        monkeypatch.setenv('DEEPGYM_HARBOR_STRICT', '1')
    monkeypatch.setattr(
        'deepgym.core.DeepGym.__init__', lambda *a, **kw: pytest.fail('client started')
    )
    with pytest.raises(IncompatibleTaskError, match=reason):
        cli_screen.run(_screen(tmp_path, mode, flag))
    assert not service.opened


def test_harbor_screen_runs_one_relayed_session(
    service: StandIn,
    tmp_path: Path,
    keys: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    monkeypatch.setattr(
        'deepgym.screen_runner.openai_reply', lambda *a, **kw: pytest.fail('single reply')
    )
    args = _screen(tmp_path, 'e2b', '--host-relay', '--skip-start-state')
    cli_screen.run(args)
    header, row, summary = map(json.loads, args.out.read_text().splitlines())
    assert header['sandbox_lifetime_s'] == 24 * 3600
    ((task_id, settings),) = header['harbor_settings'].items()
    assert task_id in header['tasks'] and settings['agent_network'] == 'no-network'
    assert settings['verifier_network_set'] and not settings['unknown_keys']
    out = capsys.readouterr().out
    assert f'{task_id}\n  agent: network=no-network (set), timeout=none (default)\n' in out
    assert out.endswith(': easy.\n') and 'metadata.json' not in out  # which it does not have
    assert summary['attempts'] == row['valid'] == 1
    (attempt,) = row['attempts']
    assert attempt['score'] == 1 and service.config['relay']
    trace = load_trace(traces_dir() / f'{attempt["trace_id"]}.jsonl')
    assert trace.provenance.harbor and trace.steps[0].action.action_type == 'cli'
    assert service.agent.deleted and service.grader.deleted


@pytest.mark.parametrize(
    ('grader', 'stopped'),
    [
        (lambda: _box(_PASS, blocked=False), 'the task is solved before the agent acts'),
        (
            lambda: _box(('for name in reward.json', 'none\n'), blocked=False),
            'the verifier failed on the untouched start state: policy_sandbox_failure: '
            'tests/test.sh finished without writing a reward',
        ),
        (_hangs, 'the verifier did not finish on the untouched start state: The run exceeded'),
    ],
    ids=['solved', 'no reward', 'hangs'],
)
def test_harbor_screen_grades_the_start_state_before_any_session(
    service: StandIn,
    tmp_path: Path,
    keys: None,
    grader: Callable[[], FakeSandbox],
    stopped: str,
) -> None:
    service.grader = grader()
    args = _screen(tmp_path, 'e2b', '--host-relay')
    with pytest.raises(SystemExit, match='2'):  # nothing was measured
        cli_screen.run(args)
    _, row, summary = map(json.loads, args.out.read_text().splitlines())
    assert row['start_state']['stopped'].startswith(stopped)
    assert summary['attempts'] == 0 and not service.config  # no CLI session was started
    assert service.agent.deleted and service.grader.deleted
