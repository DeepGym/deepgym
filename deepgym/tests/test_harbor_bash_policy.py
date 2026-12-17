"""Harbor Bash run policy: strict settings, process isolation and snapshot failure verdicts."""

from pathlib import Path

import pytest

from deepgym import DeepGym
from deepgym.harbor import HarborEnvironment
from tests.test_harbor_isolation import _ENCODED, _PASS, _RUN_TESTS, _box, _FakeClient
from tests.test_harbor_snapshot import (
    Service,
    _task,
    snapshot_service,  # noqa: F401
)
from tests.test_harbor_task_config import task_folder


@pytest.mark.parametrize(
    ('value', 'expected'),
    [
        ('true', True),
        ('1', True),
        ('ON', True),
        ('yes', True),
        ('off', False),
        ('0', False),
        ('no', False),
        ('false', False),
    ],
)
def test_strict_environment_switch(
    monkeypatch: pytest.MonkeyPatch, value: str, expected: bool
) -> None:
    monkeypatch.setenv('DEEPGYM_HARBOR_STRICT', value)
    assert DeepGym(mode='local').strict is expected
    assert DeepGym(mode='local', strict=True).strict


def test_invalid_strict_setting_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('DEEPGYM_HARBOR_STRICT', 'tru')
    with pytest.raises(ValueError, match='DEEPGYM_HARBOR_STRICT'):
        DeepGym(mode='local', strict=True)
    with pytest.raises(ValueError, match='DEEPGYM_HARBOR_STRICT'):
        DeepGym(mode='local')


@pytest.mark.parametrize('provider', ['docker', 'apple', 'daytona'])
@pytest.mark.parametrize('blocked', [False, True])
def test_script_records_the_process_context_it_used(
    tmp_path: Path, provider: str, blocked: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = (
        '[environment]\nallow_internet=true\ndocker_image="fixture"\nworkdir="/app"\n'
        '[verifier]\nnetwork_mode="no-network"'  # a Docker grader has no network
    )
    env = HarborEnvironment.from_dir(task_folder(tmp_path, config))
    boxes = _FakeClient()
    boxes.backend = provider
    agent = _box(_ENCODED, blocked=blocked)
    grader = _box(_PASS, blocked=blocked)
    pair = iter((agent, grader))
    monkeypatch.setattr(boxes, 'open_sandbox', lambda env: next(pair))
    result = env.run_with_deepgym(boxes, 'true')
    assert result.passed and not result.metrics['agent_network']
    command = next(c for c in agent.commands if 'agent.sh' in c)
    assert ('--pid=' in command) is not blocked
    assert result.metrics['process_context'] == ('sandbox' if blocked else 'isolated')


@pytest.mark.parametrize(
    'failure', ['stop', 'snapshot', 'snapshot-api', 'open', 'open-api', 'path']
)
def test_snapshot_cleanup_on_failure(tmp_path: Path, service: Service, failure: str) -> None:
    service.failure = failure
    result = DeepGym(mode='e2b').run_batch(_task(tmp_path), ['true']).results[0]
    assert result.score == 0
    if failure.endswith('-api'):
        assert not result.has_verdict
    else:
        assert result.has_verdict and result.error_type == 'policy_sandbox_failure'
    if failure.startswith('snapshot'):
        assert result.metrics['failure_phase'] == 'snapshot'
        assert result.metrics['failure_kind'] == (
            'SandboxError' if failure == 'snapshot' else 'ConnectionError'
        )
    assert ('snapshot' in service.events) == (failure != 'stop')
    assert 'kill fixture' in service.events
    assert ('drop saved:tag' in service.events) == (failure in ('open', 'open-api', 'path'))
    assert ('kill saved:tag' in service.events) == (failure == 'path')
    assert not any(_RUN_TESTS in c for c in service.grader.commands)
