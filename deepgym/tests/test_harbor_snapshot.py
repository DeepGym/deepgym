"""E2B restores a stopped Harbor agent's filesystem only for a shared task."""

import base64
import shlex
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from deepgym import DeepGym
from deepgym.exceptions import SandboxError, SandboxUnreachableError
from deepgym.harbor import HarborEnvironment
from deepgym.harbor.snapshot import reset
from deepgym.sandboxes import TRUSTED_PATH, ExecResult
from tests.local_box import local_box_backend
from tests.test_harbor_isolation import _PASS, _RUN_TESTS, _box, _inner
from tests.test_harbor_task_config import task_folder
from tests.test_sandboxes import e2b_commands, e2b_program, provider_box


class Service:
    """Two independent VMs and one snapshot. Record creation and deletion in order."""

    failure = ''
    strict = True
    """Whether the agent ran in a process namespace of its own, which a snapshot needs stopped."""

    def __init__(self) -> None:
        self.events: list[str] = []
        self.agent = _box(('realpath -- /app', '/app'))
        self.snapshot_name = ''
        self.snapshot_mode: str | None = None
        self.teardown_dirs: list[object] = []
        self.grader = _box(_PASS, ('realpath -- /app', '/app'))

    def snapshot(self, name: str, *, mode: str, request_timeout: float) -> SimpleNamespace:
        self.snapshot_name = name
        self.snapshot_mode = mode
        stopped = any('control.py stop' in command for command in self.agent.commands)
        assert stopped is self.strict
        self.events.append('snapshot')
        if self.failure == 'snapshot':
            raise SandboxError('snapshot failed')
        if self.failure == 'snapshot-api':
            raise ConnectionError('provider unavailable')
        return SimpleNamespace(snapshot_id='saved:tag')

    def create(self, *, template: str, allow_internet_access: bool, **kwargs: object) -> object:
        self.events.append(f'open {template} {allow_internet_access}')
        fake = self.agent if template == 'fixture' else self.grader
        if self.failure == 'open' and fake is self.grader:
            raise SandboxError('open failed')
        if self.failure == 'open-api' and fake is self.grader:
            raise ConnectionError('provider unavailable')

        def run(command: str, **options: object) -> SimpleNamespace:
            if 'control.py stop' in command or 'realpath -- /tmp/work' in command:
                self.teardown_dirs.append(options.get('cwd'))
            result = fake.exec(e2b_program(command))
            if self.failure == 'ownership' and 'chown -hR 0:0 /app' in command:
                result = ExecResult(1, 'could not take ownership')
            if self.failure == 'stop' and 'control.py stop' in command:
                result = ExecResult(1, 'teardown failed')
            if self.failure == 'path' and fake is self.grader and 'root would run' in command:
                result = ExecResult(1, 'unsealed')
            return SimpleNamespace(exit_code=result.exit_code, stdout=result.output, stderr='')

        return SimpleNamespace(
            sandbox_id=template,
            create_snapshot=self.snapshot,
            commands=e2b_commands(run),
            files=SimpleNamespace(
                write=lambda path, content, **options: fake.upload(content, path)
            ),
            kill=lambda **options: self.events.append(f'kill {template}'),
        )


@pytest.fixture(name='service')
def snapshot_service(monkeypatch: pytest.MonkeyPatch) -> Service:
    provider, _, _ = provider_box(monkeypatch, 'e2b')
    monkeypatch.setattr(sys.modules['deepgym.sandboxes.e2b'], 'E2BSandbox', type(provider))
    sdk = sys.modules['e2b'].Sandbox
    service = Service()
    monkeypatch.setattr(sdk, 'create', service.create)
    monkeypatch.setattr(
        sdk, 'delete_snapshot', lambda key: service.events.append(f'drop {key}'), raising=False
    )
    monkeypatch.setenv('DEEPGYM_HARBOR_STRICT', '1')
    return service


def _task(tmp_path: Path, artifacts: str = 'artifacts=[]') -> HarborEnvironment:
    config = (
        f'{artifacts}\n[environment]\ndocker_image="fixture"\nworkdir="/app"\n'
        '[verifier]\nnetwork_mode="public"'
    )
    return HarborEnvironment.from_dir(task_folder(tmp_path, config))


@pytest.mark.parametrize('artifacts', ['artifacts=[]', ''])
def test_grade_final_filesystem(tmp_path: Path, service: Service, artifacts: str) -> None:
    result = DeepGym(mode='e2b').run(_task(tmp_path, artifacts), 'touch output')
    assert result.passed and result.metrics and result.metrics['grading_mode'] == 'snapshot'
    assert service.snapshot_mode == result.metrics['snapshot_mode'] == 'full'
    assert service.events == [
        'open fixture False',
        'snapshot',
        'kill fixture',
        'open saved:tag True',
        'kill saved:tag',
        'drop saved:tag',
    ]
    assert result.sandbox_id == 'saved:tag'
    solve = next(c for c in service.agent.commands if 'agent.sh' in c)
    assert '--pid=' in solve and '--net=' in solve and '--no-new-privs' in solve
    commands = service.grader.commands
    assert not any('useradd' in cmd or 'tar -xzpf' in cmd for cmd in commands)
    assert not any(p.startswith('/tests/') for p in service.agent.uploads)
    assert any('root would run' in c for c in commands)
    assert any('rm -rf /tests' in c for c in commands)
    assert any('rm -rf /logs/verifier' in c for c in commands)
    assert any(_RUN_TESTS in c and '--net=' not in c for c in commands)


def test_snapshot_grader_owns_the_workdir_before_testing(tmp_path: Path, service: Service) -> None:
    """Tools that check ownership see the same owner as after an archive restore."""
    assert DeepGym(mode='e2b').run(_task(tmp_path), 'true').passed
    commands = service.grader.commands
    checked = next(i for i, cmd in enumerate(commands) if 'realpath -- /app' in cmd)
    owned = next(
        i for i, cmd in enumerate(commands) if 'chown -hR 0:0 /app && chmod -R a-st /app' in cmd
    )
    tested = next(i for i, cmd in enumerate(commands) if _RUN_TESTS in cmd)
    assert checked < owned < tested
    assert not any('chown -hR 0:0 /app' in cmd for cmd in service.agent.commands)


def test_snapshot_reset_and_test_upload_order(
    tmp_path: Path, service: Service, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = _task(tmp_path)
    env.harbor_task.tests['test.sh'] = b'#!/bin/bash\nexit 0\n'
    grader = service.grader
    upload = grader.upload

    def record(content: bytes, path: str) -> None:
        grader.commands.append(f'upload {path}')
        upload(content, path)

    monkeypatch.setattr(grader, 'upload', record)
    assert DeepGym(mode='e2b').run(env, 'true').passed
    commands = [
        _inner(shlex.split(c)[-1]) if c.startswith('/usr/bin/timeout ') else c
        for c in grader.commands
    ]
    reset = commands.index(  # the staging folder root's alone before anything lands there
        'rm -rf /tests /solution /opt/deepgym-harbor && mkdir /tests && '
        'mkdir -m 700 /opt/deepgym-harbor'
    )
    probe = commands.index('upload /opt/deepgym-harbor/test.sh-first-line')
    own = next(i for i, c in enumerate(commands) if 'chown -hR 0:0 /app' in c)
    staged = commands.index('upload /opt/deepgym-harbor/tests.tgz')
    reward = next(i for i, c in enumerate(commands) if c.startswith('rm -rf /logs/verifier && '))
    assert reset < probe < own < staged < reward


def test_snapshot_reset_raises_on_nonzero_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    from deepgym.session import SandboxBackend

    backend = SandboxBackend(_box(), '/app')
    monkeypatch.setattr(backend, 'exec_trusted', lambda *args: ExecResult(1, 'disk full'))
    with pytest.raises(SandboxError, match='disk full'):
        reset(backend)


@pytest.mark.parametrize(
    ('kept', 'path'),
    [
        ('/opt/login\0/opt/venv/bin\0/usr/bin\0', '/opt/venv/bin:/usr/bin:/opt/login'),
        ('', TRUSTED_PATH),
    ],
    ids=['some', 'none'],
)
def test_snapshot_tests_get_what_the_image_set_before_the_agent_ran(
    tmp_path: Path, service: Service, kept: str, path: str
) -> None:
    """Of PATH, the folders where nobody but root can change a program, and last those that a start
    file adds. The check that they can start gets the same."""
    image = 'PATH=/opt/venv/bin:/opt/open:/usr/bin\0LANG=C.UTF-8\0'
    record = ('image-env', f'image-env {base64.b64encode(image.encode()).decode()}')
    listed = ('/usr/bin/env -0', image.replace('PATH=', 'PYTHONPATH=/opt/ros\0PATH=/opt/login:'))
    service.agent = _box(('realpath -- /app', '/app'), record, listed)
    planted = ('/usr/bin/env -0', 'PATH=/opt/planted\0TERM=planted\0')
    service.grader = _box(_PASS, ('realpath -- /app', '/app'), planted)
    looked_at = 'for path in /bin /opt/login /opt/open /opt/venv/bin /sbin /usr/bin '
    for box in (service.agent, service.grader):
        box.answers.insert(0, (looked_at, kept))
    env = _task(tmp_path)
    env.harbor_task.tests['test.sh'] = b'#!/bin/bash\nexit 0\n'

    result = DeepGym(mode='e2b').run(env, 'true')

    for box, command in ((service.agent, ' < /dev/null'), (service.grader, _RUN_TESTS)):
        run = next(c for c in box.commands if command in c)
        assert f' PATH={path} ' in run and ' LANG=C.UTF-8 ' in run
        assert 'planted' not in run and 'PYTHONPATH' not in run
    assert result.passed and result.stderr.count('PATH') == 1


def test_a_folder_that_others_can_change_is_not_only_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend, _ = local_box_backend(tmp_path, monkeypatch)
    tmp_path.chmod(0o777)
    assert backend.only_roots([str(tmp_path), '/not there']) == ['/not there']


def test_snapshot_rechecks_workdir_after_restore(tmp_path: Path, service: Service) -> None:
    service.grader = _box(('realpath -- /app', '/other'))
    result = DeepGym(mode='e2b').run(_task(tmp_path), 'true')
    assert result.has_verdict and result.error_type == 'policy_sandbox_failure'
    assert 'work directory moved' in result.output
    assert not service.grader.uploads
    assert service.events[-2:] == ['kill saved:tag', 'drop saved:tag']


def test_snapshot_leaves_shared_tmp_alone(tmp_path: Path, service: Service) -> None:
    service.agent = _box(('realpath -- /tmp', '/tmp'), workdir='/tmp')
    service.grader = _box(_PASS, ('realpath -- /tmp', '/tmp'))
    env = _task(tmp_path)
    task = env.harbor_task.model_copy(update={'workdir': '/tmp'})
    assert DeepGym(mode='e2b').run(HarborEnvironment.from_task(task), 'true').passed
    assert not any('chown -hR 0:0 /tmp' in cmd for cmd in service.grader.commands)


def test_failed_snapshot_takeover_prevents_testing_and_cleans_up(
    tmp_path: Path, service: Service
) -> None:
    service.failure = 'ownership'
    result = DeepGym(mode='e2b').run(_task(tmp_path), 'true')
    assert result.has_verdict and result.error_type == 'policy_sandbox_failure'
    assert not any(_RUN_TESTS in cmd for cmd in service.grader.commands)
    assert service.events[-2:] == ['kill saved:tag', 'drop saved:tag']


def test_moved_workdir_is_zero_before_the_snapshot(tmp_path: Path, service: Service) -> None:
    service.agent = _box(('realpath -- /tmp/work', '/tmp/moved'), workdir='/tmp/work')
    env = _task(tmp_path)
    task = env.harbor_task.model_copy(update={'workdir': '/tmp/work'})
    script = 'mv /tmp/work /tmp/moved && ln -s /tmp/moved /tmp/work'
    result = DeepGym(mode='e2b').run_batch(HarborEnvironment.from_task(task), [script]).results[0]
    assert (
        result.has_verdict and result.score == 0 and result.error_type == 'policy_sandbox_failure'
    )
    assert 'work directory moved' in result.output
    stop = next(i for i, c in enumerate(service.agent.commands) if 'control.py stop' in c)
    checked = next(i for i, c in enumerate(service.agent.commands) if 'realpath -- /tmp/work' in c)
    assert stop < checked and service.events == ['open fixture False', 'kill fixture']
    assert service.teardown_dirs == ['/', '/']


@pytest.mark.parametrize(
    'step',
    [
        'kill -9 -1',  # the stop of what the agent's user left running
        'rm -rf /tests /solution',
        'mktemp /tests/.test.sh-start-check',
        'tar -xzf /opt/deepgym-harbor/tests.tgz',
        'rm -rf /logs/verifier && mkdir -p /logs/verifier',
    ],
)
@pytest.mark.parametrize('fault', ['enospc', 'nonzero', 'provider'])
def test_snapshot_setup_failure(
    tmp_path: Path, service: Service, monkeypatch: pytest.MonkeyPatch, step: str, fault: str
) -> None:
    _task(tmp_path)
    (tmp_path / 'tests/test.sh').write_text('#!/bin/bash\nexit 0\n')
    env = HarborEnvironment.from_dir(tmp_path)
    real = service.grader.exec

    def fail(command: str, **options: object) -> ExecResult:
        if step not in command:
            return real(command, **options)
        if fault == 'provider':
            raise SandboxUnreachableError('provider unavailable')
        if fault == 'enospc':
            raise OSError(28, 'No space left on device')
        return ExecResult(1, 'No space left on device')

    monkeypatch.setattr(service.grader, 'exec', fail)
    result = DeepGym(mode='e2b').run_batch(env, ['true']).results[0]
    assert result.has_verdict is (fault != 'provider') and result.score == 0
    if fault == 'provider':
        assert result.error_type == 'sandbox_error' and 'provider unavailable' in result.output
    else:
        assert result.error_type == 'policy_sandbox_failure'
        assert 'No space left on device' in result.output
    assert not any(_RUN_TESTS in c for c in service.grader.commands)
    assert service.events[-2:] == ['kill saved:tag', 'drop saved:tag']


@pytest.mark.parametrize('failure', ['persistent', 'transient', 'runtime'])
def test_snapshot_delete_error_after_a_passing_grade(
    tmp_path: Path,
    service: Service,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    calls: list[str] = []
    sdk = sys.modules['e2b']

    def drop(key: str) -> bool:
        calls.append(key)
        if failure == 'runtime':
            raise RuntimeError('E2B API unavailable')
        if failure == 'persistent' or len(calls) == 1:
            raise sdk.SandboxException('503: service unavailable')
        return True

    monkeypatch.setattr(sdk.Sandbox, 'delete_snapshot', drop)
    result = DeepGym(mode='e2b').run(_task(tmp_path), 'touch output')
    assert result.has_verdict and result.passed and result.score == 1
    assert service.snapshot_name.startswith('deepgym-') and 'kill saved:tag' in service.events
    assert calls == ['saved:tag', 'saved:tag'] and 'saved:tag' in caplog.text
