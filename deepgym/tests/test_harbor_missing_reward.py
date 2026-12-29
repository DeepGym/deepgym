"""Verify Harbor's reward boundary with trusted scripts in local temporary workspaces."""

import base64
import io
import subprocess
import tarfile
from pathlib import Path

import pytest

from deepgym import DeepGym
from deepgym.exceptions import SandboxDiedError, SandboxError, SandboxUnreachableError
from deepgym.harbor import HarborEnvironment, HarborTask
from deepgym.harbor.grading import grade
from deepgym.harbor.reward_file import read_reward_command
from deepgym.harbor.task import HarborArtifact
from deepgym.sandboxes import ExecResult, SandboxTimeoutError
from tests.harbor_folder_support import UNPACKS
from tests.test_harbor import HELLO
from tests.test_harbor_isolation import _ENCODED, _WORKSPACE, _box


@pytest.mark.parametrize('script,score', [('mkdir -p .git', 0.0), ('touch finished', 1.0)])
def test_workspace_junk_cannot_mask_a_harbor_run(
    tmp_path: Path, local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch, script: str, score: float
) -> None:
    agent, grader = _box(), _box()
    boxes = iter((agent, grader))
    monkeypatch.setattr(local_dg, 'open_sandbox', lambda env: next(boxes))
    work, restored, tests_dir, rewards = (
        tmp_path / n for n in ('work', 'graded', 'tests', 'rewards')
    )
    for folder in (work, restored, tests_dir, rewards):
        folder.mkdir()
    task = HarborEnvironment.from_dir(HELLO).harbor_task.model_copy(
        update={
            'tests': {
                'test.sh': b'if [ -d .git ]; then exit 2; fi\n'
                b'test -f finished && echo 1 > "$REWARD_DIR/reward.txt"\n'
            }
        }
    )

    scripts: dict[str, bytes] = {}
    monkeypatch.setattr(agent, 'upload', lambda content, path: scripts.update({path: content}))
    agent_exec = agent.exec
    grader_exec = grader.exec

    def run_agent_command(command: str, **kwargs: object) -> ExecResult:
        if 'bash /opt/deepgym-harbor/agent.sh' in command:
            proc = subprocess.run(
                ['bash'],
                input=scripts['/opt/deepgym-harbor/agent.sh'],
                cwd=work,
                env={},
                capture_output=True,
            )
            return ExecResult(proc.returncode, proc.stdout.decode())
        if 'base64 /opt' in command:
            stream = io.BytesIO()
            with tarfile.open(fileobj=stream, mode='w:gz') as archive:
                archive.add(work, arcname='.')
            return ExecResult(0, base64.b64encode(stream.getvalue()).decode())
        return agent_exec(command, **kwargs)

    def upload_to_grader(content: bytes, path: str) -> None:
        with tarfile.open(fileobj=io.BytesIO(content), mode='r:gz') as archive:
            archive.extractall(
                tests_dir if path.endswith('/tests.tgz') else restored, filter='data'
            )

    def run_grader_command(command: str, **kwargs: object) -> ExecResult:
        if '/bin/bash -c /tests/test.sh' in command:
            proc = subprocess.run(
                ['bash', str(tests_dir / 'test.sh')],
                cwd=restored,
                env={'REWARD_DIR': str(rewards)},
                capture_output=True,
            )
            return ExecResult(proc.returncode, proc.stdout.decode())
        if 'for name in reward.json' in command:
            proc = subprocess.run(
                ['sh', '-c', read_reward_command(str(rewards))], capture_output=True, text=True
            )
            return ExecResult(proc.returncode, proc.stdout)
        return grader_exec(command, **kwargs)

    monkeypatch.setattr(agent, 'exec', run_agent_command)
    monkeypatch.setattr(grader, 'upload', upload_to_grader)
    monkeypatch.setattr(grader, 'exec', run_grader_command)

    result = local_dg.run_batch(HarborEnvironment.from_task(task), [script]).results[0]

    assert (restored / '.git').is_dir() == (score == 0)
    assert result.has_verdict, result.output
    assert (result.score, result.passed) == (score, bool(score))
    assert result.metrics and result.metrics['agent_exit_code'] == 0
    assert result.metrics['tests_exit_code'] == (2 if score == 0 else 0)
    assert result.exit_code == (1 if score == 0 else 0)
    assert result.error_type == ('policy_sandbox_failure' if score == 0 else None)
    assert agent.deleted and grader.deleted


@pytest.mark.parametrize(
    'listing',
    [
        'reward.txt\npassed',
        'reward.txt\nnan',
        'reward.txt\n1.5',
        'reward.json\n[1]',
        'reward.json\n{"a": "x"}',
        'reward.json\n{"reward": 1, "style": NaN}',
        'reward.json\n{"a": ' + '[' * 100_000 + ']' * 100_000 + '}',
        f'reward.json\n{{"reward": 1{"0" * 400}}}',
        'reward.json\n{"a": 1e308, "b": 1e308}',
    ],
    ids=[
        'not_a_number',
        'nan',
        'out_of_range',
        'not_an_object',
        'not_numbers',
        'bad_component',
        'too_deep',
        'too_large_for_a_float',
        'mean_overflows',
    ],
)
def test_a_reward_the_tests_wrote_unusable_is_judged(listing: str) -> None:
    """Tests run on the agent's submission, so its code can make them write garbage (a
    crash that turns passed/total into a division by zero) as well as nothing: a judged 0
    either way, or garbage would dodge the 0 a missing reward gets."""
    box = _box(('for name in reward.json', listing))

    result = grade(box, HarborTask.from_dir(HELLO), _WORKSPACE, '/app')

    verdict = result.verifier_result
    assert (result.exit_code, verdict.score, verdict.passed) == (1, 0.0, False)
    assert verdict.error_type == 'policy_sandbox_failure'
    assert verdict.details.startswith('tests/test.sh wrote no usable reward: ')
    assert box.deleted


@pytest.mark.parametrize(
    'phase',
    ['stage', 'archive upload', 'provider outage', 'restore setup timeout', 'reward folder'],
)
def test_harbor_grader_infrastructure_still_has_no_verdict(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch, phase: str
) -> None:
    agent, grader = _box(_ENCODED), _box(('for name in reward.json', 'none'))
    boxes = iter((agent, grader))
    monkeypatch.setattr(local_dg, 'open_sandbox', lambda env: next(boxes))
    grader_exec = grader.exec
    if phase in {'archive upload', 'provider outage'}:

        def unavailable(content: bytes, path: str) -> None:
            if phase == 'provider outage':
                raise SandboxUnreachableError('provider unavailable before extraction')
            raise SandboxError('provider failed to upload the submitted archive')

        monkeypatch.setattr(grader, 'upload', unavailable)

    def fail_command(command: str, **kwargs: object) -> ExecResult:
        if phase == 'restore setup timeout' and 'rm -rf /app && mkdir -p /app' in command:
            raise SandboxTimeoutError('grader preparation timed out')
        if phase == 'stage' and 'chmod +x /tests/test.sh' in command:
            return ExecResult(1, 'cannot stage grader')
        # Emptying the reward folder comes before the tests; a reward read after them that
        # fails is the agent's 0 (tests/test_harbor_test_exit.py).
        if phase == 'reward folder' and 'rm -rf /logs/verifier' in command:
            return ExecResult(1, 'read-only file system')
        return grader_exec(command, **kwargs)

    monkeypatch.setattr(grader, 'exec', fail_command)
    result = local_dg.run_batch(HarborEnvironment.from_dir(HELLO), ['mkdir -p .git']).results[0]
    expected_error = 'timeout' if phase == 'restore setup timeout' else 'sandbox_error'
    assert not result.has_verdict and result.error_type == expected_error, result
    assert agent.deleted and grader.deleted


@pytest.mark.parametrize('declared', [True, False], ids=['artifacts', 'legacy-workdir'])
@pytest.mark.parametrize(
    'failure',
    [
        'File name too long',
        'No space left on device',
        SandboxTimeoutError('extraction timed out'),
        SandboxDiedError('sandbox stopped during extraction'),
    ],
)
def test_harbor_restore_failure_is_judged(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch, declared: bool, failure: str | Exception
) -> None:
    agent, grader = _box(_ENCODED), _box()
    boxes = iter((agent, grader))
    monkeypatch.setattr(local_dg, 'open_sandbox', lambda env: next(boxes))
    task = HarborEnvironment.from_dir(HELLO).harbor_task
    if declared:
        task = task.model_copy(update={'artifacts': (HarborArtifact(source='answer.txt'),)})
    grader_exec = grader.exec

    def fail_unpack(command: str, **kwargs: object) -> ExecResult:
        if (UNPACKS if declared else 'tar -xzpf') in command:
            if isinstance(failure, Exception):
                raise failure
            return ExecResult(1, failure)
        return grader_exec(command, **kwargs)

    monkeypatch.setattr(grader, 'exec', fail_unpack)
    result = local_dg.run_batch(
        HarborEnvironment.from_task(task), ['echo ok > answer.txt']
    ).results[0]
    assert (
        result.has_verdict and result.score == 0 and result.error_type == 'policy_sandbox_failure'
    )
    assert str(failure) in result.output
    assert agent.deleted and grader.deleted


def test_harbor_test_script_timeout_is_judged(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent, grader = _box(_ENCODED), _box()
    boxes = iter((agent, grader))
    monkeypatch.setattr(local_dg, 'open_sandbox', lambda env: next(boxes))
    grader_exec = grader.exec

    def timeout_tests(command: str, **kwargs: object) -> ExecResult:
        if '/bin/bash -c /tests/test.sh' in command:
            raise SandboxTimeoutError('test command timed out')
        return grader_exec(command, **kwargs)

    monkeypatch.setattr(grader, 'exec', timeout_tests)
    env = HarborEnvironment.from_dir(HELLO)
    result = local_dg.run_batch(env, ['echo ok > answer.txt']).results[0]
    assert result.has_verdict and result.score == 0 and result.error_type == 'solution_timeout'
    assert str(int(env.harbor_task.verifier_timeout_sec)) in result.output
    assert agent.deleted and grader.deleted
