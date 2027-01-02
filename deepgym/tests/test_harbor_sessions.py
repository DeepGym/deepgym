"""Imported tasks run either CLI through the usual supervisor, capture and grading."""

import json
import shlex
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

import pytest

from deepgym import DeepGym, _cli_worker, cli_runtime
from deepgym.agents import ClaudeCodeAgent, CodexAgent
from deepgym.cli_host_login import DUMMY
from deepgym.exceptions import DeepGymError, IncompatibleTaskError
from deepgym.harbor import HarborEnvironment
from deepgym.harbor.agent import collect_submission
from deepgym.sandboxes import ExecResult
from deepgym.session import SandboxBackend, _vm_account
from tests.agents.test_cli import stream
from tests.cli_relay_stand_ins import HOST_KEY
from tests.harbor_cli_support import StandIn, _task, cli_service  # noqa: F401
from tests.test_harbor_isolation import _RUN_TESTS
from tests.test_harbor_task_config import task_folder
from tests.test_sandboxes import FakeSandbox


@pytest.mark.parametrize('agent_type', [ClaudeCodeAgent, CodexAgent])
def test_live_cli_uses_a_fresh_grader_after_teardown(
    service: StandIn, tmp_path: Path, agent_type: type[ClaudeCodeAgent | CodexAgent]
) -> None:
    agent = agent_type(model='fixture-model', api_key=HOST_KEY, host_relay=True)
    result, grade = DeepGym(mode='e2b', strict=True).run_episode(
        _task(tmp_path, permit=True), agent
    )
    assert result.termination_reason == 'completed'
    assert grade.passed and grade.sandbox_id == 'grade'
    assert grade.metrics and grade.metrics['agent_network'] is False
    assert result.trajectory.harbor and result.trajectory.harbor.agent_user == 'dgagent'
    assert grade.metrics['process_context'] == 'isolated' and not service.config['vm_context']
    assert grade.metrics['grading_mode'] == 'artifacts'
    assert service.opened == [
        ('base-cli', cli_runtime.CLI_EGRESS_HOSTS, False),
        ('grader', (), True),
    ]
    assert service.config['cwd'] == '/app'
    assert '--net=/opt/deepgym-netns' in service.config['prefix']
    assert (
        '--reuid=997' in service.config['prefix'] and '--no-new-privs' in service.config['prefix']
    )
    commands = service.agent.commands
    stop = next(i for i, c in enumerate(commands) if 'control.py stop' in c)
    collect = next(i for i, c in enumerate(commands) if '/app/result.txt' in c)
    assert (
        stop < collect and '--pid=' not in commands[collect] and '--reuid=997' in commands[collect]
    )
    assert not any(_RUN_TESTS in c for c in commands)
    assert any(_RUN_TESTS in c for c in service.grader.commands)
    assert all(b.deleted for b in (service.agent, service.grader))
    (step,) = result.trajectory.steps
    assert step[1].events == tuple(stream(service.config['argv'][0]))


@pytest.mark.parametrize('permit', [True, False])
def test_cli_network_follows_task(service: StandIn, tmp_path: Path, permit: bool) -> None:
    agent = CodexAgent(model='fixture-model', api_key='test-key', allow_model_credentials=True)
    _, grade = DeepGym(mode='e2b').run_episode(_task(tmp_path, permit=permit), agent)
    assert grade.passed and grade.metrics['agent_network'] is permit
    assert service.opened[0][2] is permit
    assert bool(service.config['namespace']) is not permit
    assert ('--net=/opt/deepgym-netns' in service.config['prefix']) is not permit
    assert service.config['vm_context'] and service.config['uid'] == 0
    assert '--reuid=0' in service.config['prefix']
    assert not any(arg.startswith(('--pid', '--mount')) for arg in service.config['prefix'])
    assert _cli_worker.INIT not in service.config['prefix']  # the supervisor reaps there
    assert grade.metrics['process_context'] == 'vm' and grade.metrics['agent_user'] == 'root'


@pytest.mark.parametrize('snapshot', [False, True])
def test_unfinished_agent_cannot_be_graded(
    service: StandIn, tmp_path: Path, snapshot: bool
) -> None:
    task = _task(tmp_path)
    if snapshot:
        task = HarborEnvironment.from_dir(
            task_folder(tmp_path, '[environment]\ndocker_image="base"\nworkdir="/app"')
        )
    with DeepGym(mode='e2b').session(task) as session:
        session.start()
        assert session.trajectory.harbor.snapshot_mode == ('full' if snapshot else None)
        with pytest.raises(DeepGymError, match='finish and stop'):
            session.score()
    assert len(service.opened) == 1 and service.agent.deleted


@pytest.mark.parametrize('failure', ['provider', 'setup'])
def test_an_external_stop_is_not_a_zero(service: StandIn, tmp_path: Path, failure: str) -> None:
    service.failure = failure
    agent = CodexAgent(model='fixture-model', api_key='test-key', allow_model_credentials=True)
    result, grade = DeepGym(mode='e2b').run_episode(_task(tmp_path), agent)
    assert result.termination_reason == grade.error_type == f'{failure}_error'
    assert not grade.has_verdict
    assert result.trajectory.harbor and result.trajectory.harbor.process_context == 'vm'
    assert grade.metrics and grade.metrics['process_context'] == 'vm'
    assert len(service.opened) == 1 and service.agent.deleted


@pytest.mark.parametrize('strict', [False, True])
@pytest.mark.parametrize('agent_type', [ClaudeCodeAgent, CodexAgent])
def test_harbor_relay_request(
    service: StandIn, tmp_path: Path, strict: bool, agent_type: type[ClaudeCodeAgent | CodexAgent]
) -> None:
    agent = agent_type(model='fixture-model', api_key=HOST_KEY, host_relay=True)
    _, grade = DeepGym(mode='e2b', strict=strict).run_episode(_task(tmp_path, permit=True), agent)
    assert grade.passed and HOST_KEY not in json.dumps(service.config)
    key, paths = (
        ('CODEX_API_KEY', ['/responses', '/responses/compact'])
        if agent_type is CodexAgent
        else ('ANTHROPIC_API_KEY', ['/v1/messages', '/v1/messages/count_tokens'])
    )
    assert service.config['env'][key] == DUMMY
    if agent_type is ClaudeCodeAgent:
        assert service.config['env'].get('IS_SANDBOX') == (None if strict else '1')
    assert service.config['relay']['paths'] == paths


@pytest.mark.parametrize('relay', [True, False])
def test_strict_refuses_credential_opt_in(service: StandIn, tmp_path: Path, relay: bool) -> None:
    agent = CodexAgent(
        model='fixture-model', api_key=HOST_KEY, host_relay=relay, allow_model_credentials=True
    )
    with pytest.raises(IncompatibleTaskError, match='host_relay'):
        DeepGym(mode='e2b', strict=True).run_episode(_task(tmp_path), agent)
    assert not service.config


def test_local_cli_is_refused(tmp_path: Path) -> None:
    with pytest.raises(IncompatibleTaskError, match='local'):
        DeepGym(mode='local').session(_task(tmp_path))


def test_non_cli_agent_refused_before_open(service: StandIn, tmp_path: Path) -> None:
    with pytest.raises(IncompatibleTaskError, match='CLI agent'):
        DeepGym(mode='e2b').run_episode(_task(tmp_path), lambda observation: pytest.fail('ran'))
    assert not service.opened


def test_numeric_image_group_supersedes_default(tmp_path: Path) -> None:
    class Account(FakeSandbox):
        def exec(self, command: str, **options: object) -> ExecResult:
            # Resolve a numeric uid absent from passwd, regardless of the host's accounts.
            script = 'getent() { return 1; }\n' + shlex.split(command)[-1]
            result = subprocess.run(
                ['/bin/sh', '-c', script], cwd=tmp_path, capture_output=True, text=True
            )
            return ExecResult(result.returncode, result.stdout)

    assert _vm_account(Account(False, []), '1000:1001') == ('1000', '1001', '/')


def test_strict_requires_a_relay_before_staging(service: StandIn, tmp_path: Path) -> None:
    request = cli_runtime.CliRequest(
        argv=('codex',), provider='openai', env={'CODEX_API_KEY': HOST_KEY}, timeout=None
    )
    with DeepGym(mode='e2b', strict=True).session(_task(tmp_path)) as session:
        session.start()
        with pytest.raises(IncompatibleTaskError, match='host_relay'):
            session.run_cli(request, lambda event: None)
    assert not service.config


@pytest.mark.parametrize('stopped', [False, True])
def test_grading_needs_both_acknowledgements(
    service: StandIn, tmp_path: Path, stopped: bool
) -> None:
    with DeepGym(mode='e2b').session(_task(tmp_path)) as session:
        session.start()
        session._cli_finalized = not stopped
        session._backend.agent_stopped = stopped
        with pytest.raises(DeepGymError, match='finish and stop'):
            session.score()
    assert len(service.opened) == 1


def test_capture_refuses_an_active_agent(service: StandIn, tmp_path: Path) -> None:
    with DeepGym(mode='e2b').session(_task(tmp_path)) as session, ExitStack() as snapshots:
        session.start()
        assert isinstance(session._backend, SandboxBackend)
        with pytest.raises(DeepGymError, match='active agent'):
            collect_submission(session._backend, None, 0, session.trajectory.harbor, snapshots, [])


def test_supervisor_stops_remaining_children(monkeypatch: pytest.MonkeyPatch) -> None:
    exits = iter([(0, 0), (19, 0)])
    killed = []

    def wait(pid: int, flags: int) -> tuple[int, int]:
        try:
            return next(exits)
        except StopIteration:
            raise ChildProcessError from None

    with monkeypatch.context() as patch:
        patch.setattr(_cli_worker.os, 'waitpid', wait)
        patch.setattr(_cli_worker.os, 'kill', lambda pid, sig: killed.append((pid, sig)))
        patch.setattr(Path, 'read_text', lambda self: '19')
        _cli_worker._stop_descendants()
    assert killed == [(19, _cli_worker.signal.SIGKILL)]


@pytest.mark.parametrize('strict', [False, True])
def test_modal_refused_before_cli_or_strict_script(
    service: StandIn, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, strict: bool
) -> None:
    monkeypatch.setattr('deepgym.core.check_provider', lambda name: None)
    client = DeepGym(mode='modal', strict=strict)
    env = _task(tmp_path)
    with pytest.raises(IncompatibleTaskError, match='E2B'):
        client.session(env)
    if strict:
        with pytest.raises(IncompatibleTaskError, match='Strict Harbor.*Modal'):
            env.run_agent_phase(client, 'true')
    assert not service.opened


def test_short_cli_allocation_is_deleted_before_setup(
    service: StandIn, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys
    from types import SimpleNamespace

    config = '[environment]\nworkdir="/app"\ndocker_image="base"\ncpus=1\nmemory_mb=4096'
    env = HarborEnvironment.from_dir(task_folder(tmp_path, config))
    monkeypatch.setattr(
        sys.modules['e2b'].Sandbox,
        'get_info',
        lambda sid: SimpleNamespace(cpu_count=1, memory_mb=1024),
        raising=False,
    )
    with pytest.raises(IncompatibleTaskError, match='4096 MiB, available 1 vCPU, 1024 MiB'):
        DeepGym(mode='e2b').session(env)
    assert service.agent.deleted and not service.agent.commands and not service.agent.uploads


def test_missing_tree_acknowledgement_blocks_grading(service: StandIn, tmp_path: Path) -> None:
    service.failure = 'cleanup'
    agent = CodexAgent(model='fixture-model', api_key='test-key', allow_model_credentials=True)
    _, grade = DeepGym(mode='e2b').run_episode(_task(tmp_path), agent)
    assert not grade.passed
    assert len(service.opened) == 1 and service.agent.deleted


@pytest.mark.parametrize(('user', 'uid'), [('builder', 1001), (1001, 1001), ('root', 0)])
def test_cli_uses_declared_user(
    service: StandIn, tmp_path: Path, user: str | int, uid: int
) -> None:
    _task(tmp_path, permit=True)
    config = tmp_path / 'task.toml'
    config.write_text(config.read_text() + f'\n[agent]\nuser={json.dumps(user)}\n')
    task = HarborEnvironment.from_dir(tmp_path)
    service.agent.answers.append(('getent passwd', '1001:1001:/home/builder'))
    agent = CodexAgent(model='fixture-model', api_key='test-key', allow_model_credentials=True)
    result, grade = DeepGym(mode='e2b').run_episode(task, agent)
    assert grade.passed and grade.metrics['agent_user'] == str(user)
    assert service.config['uid'] == uid and f'--reuid={uid}' in service.config['prefix']
    assert result.trajectory.harbor.agent_user == str(user)


@pytest.mark.skipif(sys.platform != 'linux', reason='Linux process adoption')
def test_vm_supervisor_reaps_a_detached_cli_descendant() -> None:
    """A CLI can exit first, leaving a subprocess in a new session."""
    # Only the worker process should adopt or wait for children.
    command = """
import os, subprocess, sys
from deepgym._cli_worker import _adopt_descendants, _stop_descendants
_adopt_descendants()
cli = (
    "import subprocess; print(subprocess.Popen(["
    "'/bin/sleep', '30'], stdout=subprocess.DEVNULL, start_new_session=True).pid)"
)
pid = int(subprocess.check_output([sys.executable, '-c', cli]))
assert os.waitpid(pid, os.WNOHANG) == (0, 0)
_stop_descendants()
try:
    os.waitpid(pid, os.WNOHANG)
except ChildProcessError:
    pass
else:
    raise AssertionError('The CLI left a child behind')
"""
    subprocess.run([sys.executable, '-c', command], check=True, timeout=10)
