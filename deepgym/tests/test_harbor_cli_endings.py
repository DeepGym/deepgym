"""Grade a stopped Harbor CLI's state and keep the cause of any interruption."""

from contextlib import ExitStack
from pathlib import Path

import pytest

from deepgym import DeepGym, cli_runtime
from deepgym.agents import Budget, CodexAgent
from deepgym.agents.base import play_episode
from deepgym.dataset import DatasetSpec, build_dataset
from deepgym.exceptions import SandboxDiedError, SandboxExpiredError, VerifierError
from deepgym.harbor import HarborEnvironment
from deepgym.harbor.snapshot import Snapshot
from deepgym.sandboxes import ExecResult
from deepgym.session import SandboxBackend
from deepgym.traces import AgentMeta, load_trace, read_summary
from tests.cli_relay_stand_ins import HOST_KEY
from tests.harbor_cli_support import StandIn, _task, cli_service  # noqa: F401
from tests.test_harbor_isolation import _CHECK_START, _RUN_TESTS
from tests.test_harbor_task_config import task_folder

AGENT = CodexAgent(model='fixture-model', api_key=HOST_KEY, host_relay=True)


@pytest.mark.parametrize('strict', [False, True])
@pytest.mark.parametrize(
    ('task_limit', 'budget', 'source'),
    [
        (12.5, None, 'agent.timeout_sec'),
        (12.5, 100, 'agent.timeout_sec'),
        (120, 20, 'Budget.max_seconds'),
        (None, 20, 'Budget.max_seconds'),
    ],
)
def test_deadline_grades_current_state(
    service: StandIn,
    tmp_path: Path,
    keys: None,
    strict: bool,
    task_limit: float | None,
    budget: float | None,
    source: str,
) -> None:
    service.failure = 'timeout'
    task = _task(tmp_path).harbor_task.model_copy(update={'agent_timeout_sec': task_limit})
    env = HarborEnvironment.from_task(task)
    dg = DeepGym(mode='e2b', strict=strict)
    with dg.trace(env, AgentMeta(name='codex', model=AGENT.model)) as session:
        result, grade = play_episode(
            session, AGENT, task=env.task, budget=Budget(max_seconds=budget)
        )
        assert session.trace.provenance.harbor.time_limit == source
    deadline = task_limit if source == 'agent.timeout_sec' else budget
    assert deadline - 1 < service.config['timeout'] <= deadline
    assert result.termination_reason == 'time_budget'
    assert grade.has_verdict and grade.passed and grade.truncated and grade.error_type is None
    assert grade.metrics['agent_exit_code'] is None and grade.metrics['time_limit'] == source
    assert any(_RUN_TESTS in command for command in service.grader.commands)
    assert result.trajectory.harbor.time_limit == source
    assert read_summary(session.path).provenance.harbor.time_limit == source
    trace = load_trace(session.path)
    assert trace.provenance.harbor == result.trajectory.harbor
    assert build_dataset([trace], DatasetSpec()).entries[trace.trace_id].harbor.time_limit == source


@pytest.fixture
def snapshot_env(
    service: StandIn, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> HarborEnvironment:
    config = (
        'artifacts=[]\n[environment]\nworkdir="/app"\ndocker_image="base"\n'
        '[verifier]\nnetwork_mode="public"'
    )
    for vm in (service.agent, service.grader):
        vm.answers.append(('realpath -- /app', '/app'))

    def capture(backend: SandboxBackend, stack: ExitStack) -> Snapshot:
        assert backend.agent_stopped
        assert service.config or any('agent.sh' in c for c in service.agent.commands)
        return Snapshot('grader', backend)

    monkeypatch.setattr(Snapshot, 'capture', capture)
    return HarborEnvironment.from_dir(task_folder(tmp_path, config))


@pytest.mark.parametrize('strict', [False, True])
@pytest.mark.parametrize('cli', [False, True], ids=['bash', 'cli'])
@pytest.mark.parametrize('fault', ['broken-image', 'probe-127', 'probe-gone', 'provider', 'ok'])
def test_interpreter_before_and_after_the_agent(
    snapshot_env: HarborEnvironment,
    service: StandIn,
    monkeypatch: pytest.MonkeyPatch,
    strict: bool,
    cli: bool,
    fault: str,
) -> None:
    snapshot_env.harbor_task.tests['test.sh'] = b'#!/bin/bash\necho private-test\n'
    dg = DeepGym(mode='e2b', strict=strict)
    target = service.agent if fault == 'broken-image' else service.grader
    execute = target.exec
    upload = service.agent.upload

    def record(content: bytes, path: str) -> None:
        if path.endswith('/test.sh-first-line'):
            assert content == b'#!/bin/bash\n'
        if path.endswith(('/agent.sh', '/request.json')):
            assert any(_CHECK_START in c for c in service.agent.commands)
        upload(content, path)

    monkeypatch.setattr(service.agent, 'upload', record)

    def probe(command: str, **options: object) -> ExecResult:
        if _CHECK_START not in command or fault == 'ok':
            return execute(command, **options)
        if fault == 'provider':
            raise ConnectionError('provider transport failed')
        if fault == 'probe-gone':
            raise SandboxDiedError('VM stopped')
        return ExecResult(127, 'bad interpreter')

    monkeypatch.setattr(target, 'exec', probe)
    if fault == 'broken-image':
        if cli:
            with pytest.raises(VerifierError, match='bad interpreter'):
                dg.run_episode(snapshot_env, AGENT)
        else:
            grade = dg.run_batch(snapshot_env, ['true']).results[0]
            assert not grade.has_verdict and grade.error_type == 'verifier_error'
        assert service.agent.deleted and len(service.opened) == 1
        assert not service.config and not any('agent.sh' in c for c in service.agent.commands)
        return
    if cli:
        _, grade = dg.run_episode(snapshot_env, AGENT)
    else:
        grade = dg.run_batch(snapshot_env, ['true']).results[0]
    if fault == 'provider':
        assert not grade.has_verdict
    elif fault == 'ok':
        assert grade.passed
    else:
        assert (
            grade.has_verdict and grade.score == 0 and grade.error_type == 'policy_sandbox_failure'
        )
        assert grade.metrics['failure_phase'] == 'grader_setup'
    assert sum(_CHECK_START in c for c in service.agent.commands) == 1
    assert not any(path.endswith('/tests.tgz') for path in service.agent.uploads)
    assert any(_RUN_TESTS in c for c in service.grader.commands) is (fault == 'ok')
    assert service.agent.deleted and service.grader.deleted


@pytest.mark.parametrize(
    ('step', 'strict'),
    [
        ('root would run', False),
        ('realpath -- /app', False),
        ('rm -rf /tests /solution', True),
        ('tar -xzf /opt/deepgym-harbor/tests.tgz', True),
        ('rm -rf /logs/verifier', False),
    ],
)
@pytest.mark.parametrize('outage', [ConnectionError, SandboxExpiredError, None])
def test_grader_on_final_disk(
    snapshot_env: HarborEnvironment,
    service: StandIn,
    monkeypatch: pytest.MonkeyPatch,
    step: str,
    strict: bool,
    outage: type[Exception] | None,
) -> None:
    execute = service.grader.exec

    def fail(command: str, **options: object) -> ExecResult:
        if step not in command:
            return execute(command, **options)
        if outage:
            raise outage('provider interrupted setup')
        if strict:
            raise OSError(28, 'No free inodes')
        return ExecResult(1, 'Device or resource busy')

    monkeypatch.setattr(service.grader, 'exec', fail)
    _, grade = DeepGym(mode='e2b', strict=strict).run_episode(snapshot_env, AGENT)
    assert grade.score == 0 and grade.has_verdict is (outage is None)
    if outage:
        assert grade.metrics['failure_kind'] == outage.__name__
    else:
        assert grade.error_type == 'policy_sandbox_failure'
        assert grade.metrics['failure_phase'] == 'grader_setup'
        assert grade.metrics['failure_kind'] == ('OSError' if strict else 'SandboxError')
    assert not any(_RUN_TESTS in c for c in service.grader.commands)
    assert service.agent.deleted and service.grader.deleted


@pytest.mark.parametrize(
    ('fault', 'verdict', 'kind'),
    [
        (SandboxDiedError('VM stopped'), True, 'SandboxDiedError'),
        (OSError(28, 'No space left'), True, 'OSError'),
        (ConnectionError(), False, 'ConnectionError'),
        (TimeoutError(), False, 'TimeoutError'),
        (429, False, 'HTTP 429'),
        (503, False, 'HTTP 503'),
    ],
)
def test_snapshot_after_cli_exit(
    snapshot_env: HarborEnvironment,
    service: StandIn,
    monkeypatch: pytest.MonkeyPatch,
    fault: Exception | int,
    verdict: bool,
    kind: str,
) -> None:
    def fail(backend: SandboxBackend, stack: ExitStack) -> Snapshot:
        assert backend.agent_stopped and service.config
        if isinstance(fault, int):
            error = RuntimeError('provider failed')
            error.status_code = fault
            raise error
        raise fault

    monkeypatch.setattr(Snapshot, 'capture', fail)
    _, grade = DeepGym(mode='e2b').run_episode(snapshot_env, AGENT)
    assert grade.score == 0 and grade.has_verdict is verdict
    assert (grade.error_type == 'policy_sandbox_failure') is verdict
    assert grade.metrics['failure_phase'] == 'snapshot' and grade.metrics['failure_kind'] == kind
    assert len(service.opened) == 1 and service.agent.deleted


def test_full_disk_on_archive_is_judged(
    service: StandIn, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*args: object, **kwargs: object) -> bytes:
        raise OSError(28, 'No space left on device')

    monkeypatch.setattr(SandboxBackend, 'archive_workdir', fail)
    _, grade = DeepGym(mode='e2b').run_episode(_task(tmp_path), AGENT)
    assert grade.score == 0 and grade.has_verdict and grade.error_type == 'policy_sandbox_failure'
    assert (
        grade.metrics['failure_phase'] == 'archive' and grade.metrics['failure_kind'] == 'OSError'
    )
    assert service.agent.deleted and len(service.opened) == 1


@pytest.mark.parametrize(('snapshot', 'provider'), [(True, False), (True, True), (False, False)])
def test_grader_open(
    snapshot_env: HarborEnvironment,
    tmp_path: Path,
    service: StandIn,
    monkeypatch: pytest.MonkeyPatch,
    snapshot: bool,
    provider: bool,
) -> None:
    def fail(*args: object) -> None:
        if provider:
            raise ConnectionError('provider failed')
        raise OSError(28, 'No space left on device')

    monkeypatch.setattr(HarborEnvironment, '_open', fail)
    task = snapshot_env if snapshot else _task(tmp_path)
    _, grade = DeepGym(mode='e2b').run_episode(task, AGENT)
    assert grade.score == 0 and grade.has_verdict is (snapshot and not provider)
    assert grade.metrics['failure_phase'] == 'grader'
    assert grade.metrics['failure_kind'] == ('ConnectionError' if provider else 'OSError')
    if grade.has_verdict:
        assert grade.error_type == 'policy_sandbox_failure'
    assert service.agent.deleted


def test_trace_keeps_conditions_if_first_action_raises(
    service: StandIn, tmp_path: Path, keys: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    def died(*args: object) -> None:
        raise SandboxDiedError('VM stopped')

    monkeypatch.setattr(cli_runtime, '_poll', died)
    env = _task(tmp_path)
    with DeepGym(mode='e2b').trace(env, AgentMeta(name='codex')) as session:
        _, grade = play_episode(session, AGENT, task=env.task, budget=Budget())
    trace = load_trace(session.path)
    assert grade.has_verdict and not grade.passed and service.agent.deleted
    assert len(trace.steps) == 1 and trace.steps[0].error
    assert trace.provenance.harbor.process_context == 'vm'
    assert trace.provenance.harbor == session.trajectory.harbor


def test_booted_image_error_closes_session(
    service: StandIn, tmp_path: Path, keys: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failed() -> None:
        raise ConnectionError('image metadata unavailable')

    monkeypatch.setattr(service.agent, 'booted_image', failed)
    with pytest.raises(ConnectionError, match='image metadata'):
        DeepGym(mode='e2b').trace(_task(tmp_path), AgentMeta(name='codex'))
    assert service.agent.deleted
