"""Harbor screens check policy before opening a sandbox or calling a provider."""

import argparse
import json
from pathlib import Path

import pytest

from deepgym import cli_screen
from deepgym.exceptions import IncompatibleTaskError
from deepgym.traces import load_trace, traces_dir
from tests.harbor_cli_support import StandIn, _task, cli_service  # noqa: F401


def _screen(root: Path, mode: str, flag: str) -> argparse.Namespace:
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
            flag,
            '--out',
            str(root / 'report.jsonl'),
        ]
    )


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
    service: StandIn, tmp_path: Path, keys: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        'deepgym.screen_runner.openai_reply', lambda *a, **kw: pytest.fail('single reply')
    )
    args = _screen(tmp_path, 'e2b', '--host-relay')
    cli_screen.run(args)
    _, row, summary = map(json.loads, args.out.read_text().splitlines())
    assert summary['attempts'] == row['valid'] == 1
    (attempt,) = row['attempts']
    assert attempt['score'] == 1 and service.config['relay']
    trace = load_trace(traces_dir() / f'{attempt["trace_id"]}.jsonl')
    assert trace.provenance.harbor and trace.steps[0].action.action_type == 'cli'
    assert service.agent.deleted and service.grader.deleted
