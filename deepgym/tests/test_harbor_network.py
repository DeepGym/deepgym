"""Harbor agent and verifier permissions, resource requests and trace capture."""

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from deepgym import DeepGym
from deepgym.agents.completion import Reply
from deepgym.console import job_runner
from deepgym.dataset import DatasetSpec, build_dataset, verify_dataset, write_dataset
from deepgym.exceptions import IncompatibleTaskError
from deepgym.harbor import HarborEnvironment, HarborTask
from deepgym.harbor.grading import grade
from deepgym.sandboxes import open_sandbox
from deepgym.traces import AgentMeta, load_trace, traces_dir, write_trace
from deepgym.traces.completion import grade_and_trace
from tests.console_jobs_support import start_job, wait_job
from tests.test_harbor_isolation import _ENCODED, _PASS, _RUN_TESTS, _box, _FakeClient
from tests.test_harbor_snapshot import (
    _task,
    snapshot_service,  # noqa: F401
)
from tests.test_harbor_task_config import task_folder
from tests.test_sandboxes import FakeSandbox, provider_box


@pytest.mark.parametrize('provider', ['e2b', 'modal'])
@pytest.mark.parametrize(
    ('config', 'strict', 'agent', 'grader'),
    [
        ('', False, True, False),
        ('allow_internet=true', True, False, True),
        ('allow_internet=true', False, True, True),
        ('allow_internet=false', False, False, False),
        ('allow_internet=false\nnetwork_mode="public"', False, False, True),
        ('network_mode="public"', False, True, True),
        ('network_mode="allowlist"', False, False, False),
        ('allow_internet=true\nnetwork_mode="no-network"', False, False, False),
        ('allow_internet=true\n[agent]\nnetwork_mode="no-network"', False, False, True),
        ('allow_internet=true\n[verifier]\nnetwork_mode="no-network"', False, True, False),
        ('allow_internet=false\n[verifier]\nnetwork_mode="public"', False, False, True),
        ('[verifier.environment]\nnetwork_mode="public"', False, True, True),
        (
            '[verifier]\nnetwork_mode="no-network"\n[verifier.environment]\nnetwork_mode="public"',
            False,
            True,
            False,
        ),
    ],
)
def test_harbor_phase_network(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    config: str,
    strict: bool,
    agent: bool,
    grader: bool,
) -> None:
    config = (
        'artifacts=["output"]\n[environment]\nworkdir="/app"\ndocker_image="fixture"\n' + config
    )
    env = HarborEnvironment.from_dir(task_folder(tmp_path, config))
    opened: list[tuple[bool, FakeSandbox]] = []

    def create(image: str, *, internet: bool = False) -> FakeSandbox:
        assert image == 'fixture'
        box = _box(_ENCODED, _PASS, blocked=not internet)
        opened.append((internet, box))
        return box

    monkeypatch.setattr('deepgym.core.check_provider', lambda p: None)
    monkeypatch.setattr('deepgym.sandboxes.sandbox_class', lambda p: create)
    if provider == 'modal' and strict:
        with pytest.raises(IncompatibleTaskError, match='Strict Harbor.*Modal'):
            DeepGym(mode=provider, strict=True).run(env, 'true')
        assert not opened
        return
    result = DeepGym(mode=provider, strict=strict).run(env, 'true')
    assert result.passed and result.metrics
    assert result.metrics['grading_mode'] == 'artifacts'
    assert result.metrics['agent_network'] is agent and result.metrics['grader_network'] is grader
    (solve_net, solve), (test_net, test) = opened
    assert (solve_net, test_net) == (agent, grader)
    if provider == 'modal':
        assert not any('unshare --net' in c for box in (solve, test) for c in box.commands)
    command = next(c for c in solve.commands if '/agent.sh' in c)
    assert result.metrics['agent_user'] == ('dgagent' if strict else 'root')
    assert result.metrics['process_context'] == ('isolated' if strict else 'vm')
    assert ('--reuid=997' if strict else '--reuid=0') in command
    assert ('--no-new-privs' in command) is strict
    assert ('--net=' in command) is strict
    assert ('--pid=' in command) is strict
    assert any('control.py stop' in c for c in solve.commands) is strict
    assert any('/app/output' in c and 'pack' in c for c in solve.commands)
    if not strict:
        assert not any('kill -9 -1' in c for c in solve.commands)
    assert any('/app/output' in c and 'unpack' in c for c in test.commands)
    assert not any(p.startswith('/tests') for p in solve.uploads)
    assert any(_RUN_TESTS in c and '--net=' not in c for c in test.commands)
    assert solve.deleted and test.deleted


@pytest.mark.parametrize('separate', [False, True])
def test_modal_empty_artifacts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, separate: bool
) -> None:
    config = 'artifacts=[]\n[environment]\ndocker_image="fixture"\nworkdir="/app"'
    if separate:
        config += '\n[verifier.environment]\ndocker_image="grader"'
    env = HarborEnvironment.from_dir(task_folder(tmp_path, config))
    agent, grader = _box(_ENCODED, blocked=False), _box(_PASS)
    boxes = iter((agent, grader))
    monkeypatch.setattr('deepgym.core.check_provider', lambda provider: None)
    monkeypatch.setattr('deepgym.sandboxes.sandbox_class', lambda p: lambda *a, **kw: next(boxes))
    grade_result = DeepGym(mode='modal').run(env, 'true')
    assert grade_result.passed and env.harbor_task.artifacts == ()
    assert grade_result.metrics['grading_mode'] == ('artifacts' if separate else 'workdir')
    assert any('tar -C /app' in c for c in agent.commands) is not separate
    assert any('tar -xzpf' in c for c in grader.commands) is not separate
    assert agent.deleted and grader.deleted


@pytest.mark.parametrize('provider', ['e2b', 'modal'])
def test_public_network_is_one_sandbox_only(monkeypatch: pytest.MonkeyPatch, provider: str) -> None:
    box, _, created = provider_box(monkeypatch, provider)
    cls = type(box)
    monkeypatch.setattr('deepgym.sandboxes.sandbox_class', lambda p: cls)
    assert not open_sandbox(provider, internet=True).network_blocked
    if provider == 'e2b':
        assert created['allow_internet_access'] is True and created['network'] is None
        assert created['metadata']['deepgym_sandbox']
    else:
        assert created['block_network'] is False and created['tags']['deepgym_sandbox']
    assert open_sandbox(provider).network_blocked
    assert created.get('allow_internet_access', False) is False
    assert created.get('block_network', True) is True
    with pytest.raises(IncompatibleTaskError):
        open_sandbox(provider, egress=('api.example.com',), internet=True)


def test_console_traces_the_message_it_sends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, client: TestClient
) -> None:
    env = HarborEnvironment.from_dir(task_folder(tmp_path, '[environment]\ndocker_image="fixture"'))
    prompts: list[str] = []

    def answer(spec: object, prompt: str) -> Reply:
        prompts.append(prompt)
        return Reply(
            text='true', response={'text': 'true'}, stop_reason='completed', termination='completed'
        )

    boxes = _FakeClient()
    monkeypatch.setattr('deepgym.console.jobs.unavailable', lambda agent: None)
    monkeypatch.setattr('deepgym.console.jobs.load_or_404', lambda name: env)
    monkeypatch.setattr(job_runner, 'reply', answer)
    monkeypatch.setattr(DeepGym, 'open_sandbox', lambda self, env: boxes.open_sandbox(env))
    job = start_job(client, environments=['synthetic'], agent='openai-completion', model='m')
    (episode,) = wait_job(client, job['id'])['episodes']
    trace = load_trace(traces_dir() / f'{episode["trace_id"]}.jsonl')
    (prompt,) = prompts
    assert prompt.startswith(env.task.rstrip())
    assert trace.steps[0].messages[0].content == prompt
    assert trace.steps[0].action.content == 'true' and trace.result.passed
    assert trace.provenance.harbor and trace.provenance.harbor.model_dump(exclude_none=True) == {
        'agent_user': 'dgagent',
        'agent_network': False,
        'process_context': 'sandbox',
    }


@pytest.mark.usefixtures('service')
def test_full_snapshot_mode_survives_trace_replay_and_export(tmp_path: Path) -> None:
    task = _task(tmp_path)
    client = DeepGym(mode='e2b')
    reply = Reply(
        text='true', response={'text': 'true'}, stop_reason='completed', termination='completed'
    )
    provenance = client.provenance(task, AgentMeta(name='fixture'))
    trace, _ = grade_and_trace(client, task, provenance, reply, 'openai')
    saved = load_trace(write_trace(trace, tmp_path / 'trace.jsonl'))
    assert saved.result.metrics['snapshot_mode'] == 'full'
    assert saved.to_trajectory().harbor.snapshot_mode == 'full'
    export = tmp_path / 'export'
    dataset = build_dataset([saved], DatasetSpec())
    digest = write_dataset(dataset, export, name='synthetic', version='1')
    manifest = verify_dataset(export, sha256=digest)
    assert manifest.entries[saved.trace_id].harbor.snapshot_mode == 'full'


def test_early_artifact_error_also_deletes_the_grader(tmp_path: Path) -> None:
    task = HarborTask.from_dir(task_folder(tmp_path, 'artifacts=["output"]'))
    grader = _box()
    with pytest.raises(ValueError, match='overlaps'):
        grade(grader, task, b'', '/etc')
    assert grader.deleted


def test_agent_failure_keeps_its_network_record_without_a_grader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = (
        'artifacts=["x"]\n[environment]\nallow_internet=true\n'
        'workdir="/app"\ndocker_image="fixture"'
    )
    env = HarborEnvironment.from_dir(task_folder(tmp_path, config))
    monkeypatch.setattr('deepgym.core.check_provider', lambda _: None)
    box = _box(('base64 /opt', 'invalid!'), blocked=False)

    def create(image: str, *, internet: bool = False) -> FakeSandbox:
        assert internet and not box.deleted
        return box

    monkeypatch.setattr('deepgym.sandboxes.sandbox_class', lambda p: create)
    result = DeepGym(mode='e2b').run(env, 'true')
    assert not result.passed and result.metrics == {
        'agent_network': True,
        'agent_user': 'root',
        'process_context': 'vm',
        'failure_phase': 'archive',
        'failure_kind': 'SandboxError',
    }
    assert box.deleted


@pytest.fixture
def modal_service(monkeypatch: pytest.MonkeyPatch) -> tuple[ModuleType, dict]:
    box, _, created = provider_box(monkeypatch, 'modal')
    sdk = sys.modules['modal']
    monkeypatch.setattr(sdk, 'Image', SimpleNamespace(from_registry=lambda image: image))
    monkeypatch.setattr('deepgym.sandboxes.sandbox_class', lambda provider: type(box))
    monkeypatch.setattr('deepgym.core.check_provider', lambda _: None)
    for kind in ('InvalidError', 'ResourceExhaustedError'):
        monkeypatch.setattr(sdk.exception, kind, type(kind, (Exception,), {}), raising=False)
    return sdk, created


@pytest.mark.parametrize('internet', [False, True])
def test_modal_requests_each_phases_resources(
    modal_service: tuple[ModuleType, dict], tmp_path: Path, internet: bool
) -> None:
    _, created = modal_service
    config = (
        '[environment]\ndocker_image="fixture"\ncpus=3\nmemory_mb=1025\n'
        '[verifier.environment]\ncpus=4\nmemory_mb=8192'
    )
    env = HarborEnvironment.from_dir(task_folder(tmp_path, config))
    dg = DeepGym(mode='modal')
    for resources, size in (
        (env.harbor_task.resources, (3, 1025)),
        (env.harbor_task.verifier_resources, (4, 8192)),
    ):
        created.clear()
        sandbox = env._open(dg, internet, resources)
        assert (created.get('cpu'), created.get('memory')) == size
        assert created['block_network'] is not internet
        assert sandbox.network_blocked is not internet


@pytest.mark.parametrize('error', ['InvalidError', 'ResourceExhaustedError'])
def test_modal_capacity_refusal_is_incompatible(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    error: str,
    modal_service: tuple[ModuleType, dict],
) -> None:
    sdk, _ = modal_service

    def refuse(*args: object, **kwargs: object) -> None:
        raise getattr(sdk.exception, error)('Insufficient CPU capacity')

    monkeypatch.setattr(sdk.Sandbox, 'create', refuse)
    config = '[environment]\ndocker_image="fixture"\ncpus=4\nmemory_mb=8192'
    env = HarborEnvironment.from_dir(task_folder(tmp_path, config))
    result = DeepGym(mode='modal').run_batch(env, ['true']).results[0]
    assert not result.has_verdict and result.error_type == 'incompatible_task'
    assert '4' in result.output and '8192 MiB' in result.output
