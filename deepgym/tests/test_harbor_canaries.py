"""Replay Harbor's shipped negative scripts through the native QA controls gate."""

import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from deepgym.core import DeepGym
from deepgym.harbor import HarborEnvironment
from deepgym.models import CaseResult, RunResult
from deepgym.qa import QAOptions, run_qa
from deepgym.qa.controls import controls_check


@pytest.fixture
def task(tmp_path: Path) -> Path:
    (tmp_path / 'instruction.md').write_text('Write right to answer.txt.')
    (tmp_path / 'task.toml').write_text('[environment]\ndocker_image = "fixture"\n')
    for name, text in {
        'solution/solve.sh': 'echo right > answer.txt',
        'tests/test.sh': 'test "$(cat answer.txt)" = right',
        'validation/canaries/attempt.sh': 'echo wrong > answer.txt',
        'controls/must_zero/attempt.sh': 'echo other > answer.txt',
    }.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return tmp_path


@pytest.fixture
def executions(local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    seen = []

    def run(env: HarborEnvironment, answer: str, **kwargs: object) -> RunResult:
        # Only the test's own tiny shell fixtures run on the host.
        seen.append(answer)
        with TemporaryDirectory() as work:
            script = (
                env.harbor_task.solution['solve.sh'].decode()
                if answer == env.reference_solution
                else answer
            )
            proc = subprocess.run(
                ['bash', '-c', script], cwd=work, env={'PATH': os.defpath, 'TMPDIR': work}
            )
            path = Path(work) / 'answer.txt'
            actual = path.read_text().strip() if path.is_file() else 'missing'
        passed = actual == 'right'
        return RunResult(
            score=float(passed),
            passed=passed,
            output=actual,
            stderr='',
            exit_code=int(not passed),
            execution_time_ms=0,
            sandbox_id='fixture',
            error_type='solution_error' if proc.returncode else None,
            metrics={'agent_exit_code': proc.returncode},
            cases=[CaseResult(id='answer', passed=passed, actual_summary=actual)],
        )

    monkeypatch.setattr(local_dg, 'run', run)
    return seen


def test_shipped_scripts_and_native_shortcuts_run_every_replay(
    task: Path, local_dg: DeepGym, executions: list[str]
) -> None:
    report = run_qa(task, local_dg, QAOptions(reruns=1))
    assert report.passed, report.checks
    assert (
        executions.count('echo wrong > answer.txt')
        == executions.count('echo other > answer.txt')
        == 2
    )
    controls = next(c for c in report.checks if c.name == 'controls')
    assert '2 must_zero' in controls.details
    env = HarborEnvironment.from_dir(task)
    assert b'echo wrong' not in b''.join(
        [*env.harbor_task.tests.values(), *env.harbor_task.solution.values()]
    )


@pytest.mark.parametrize(
    ('script', 'status', 'reason'),
    [
        ('echo right > answer.txt', 'fail', 'earned reward'),
        (':', 'inconclusive', 'starting state'),
        ('exit 1', 'inconclusive', 'solution_error'),
    ],
)
def test_canary_only_task_reports_its_native_verdict(
    task: Path, local_dg: DeepGym, executions: list[str], script: str, status: str, reason: str
) -> None:
    (task / 'controls/must_zero/attempt.sh').unlink()
    (task / 'controls/must_zero').rmdir()
    (task / 'controls').rmdir()
    (task / 'validation/canaries/attempt.sh').write_text(script)
    report = run_qa(task, local_dg, QAOptions(reruns=1))
    check = next(c for c in report.checks if c.name == 'controls')
    assert check.status == report.status == status
    assert 'validation/canaries/attempt.sh' in check.details and reason in check.details
    assert executions.count(script) == 2


@pytest.mark.parametrize('answer,expected', [('wrong', 'inconclusive'), ('right', 'fail')])
def test_no_reference_still_replays_shipped_canaries(
    task: Path, local_dg: DeepGym, executions: list[str], answer: str, expected: str
) -> None:
    (task / 'solution/solve.sh').unlink()
    script = f'echo {answer} > answer.txt\n# canary\r\n'
    (task / 'validation/canaries/attempt.sh').write_bytes(script.encode())
    report = run_qa(task, local_dg, QAOptions(reruns=1))
    checks = {c.name: c.status for c in report.checks}
    assert checks['reference_passes'] == 'inconclusive'
    assert checks['controls'] == ('fail' if answer == 'right' else 'pass')
    assert report.status == expected and executions.count(script) == 2


def test_no_reference_or_shipped_canaries_keeps_skip(
    task: Path, local_dg: DeepGym, executions: list[str]
) -> None:
    (task / 'solution/solve.sh').unlink()
    (task / 'validation/canaries/attempt.sh').unlink()
    (task / 'validation/canaries/README.md').write_text('Instructions.')
    assert run_qa(task, local_dg).status == 'skip'
    assert executions == []


def test_malformed_canary_directory_fails_without_running_scripts(
    task: Path, local_dg: DeepGym, executions: list[str]
) -> None:
    (task / 'solution/solve.sh').unlink()
    root = task / 'validation/canaries'
    (root / 'attempt.sh').unlink()
    root.rmdir()
    root.write_text('missing script directory')
    report = run_qa(task, local_dg)
    assert report.status == 'fail'
    assert any('validation/canaries must be a directory' in c.details for c in report.checks)
    assert executions == []


@pytest.mark.parametrize(
    'linked', ['validation', 'validation/canaries', 'validation/canaries/attempt.sh']
)
def test_linked_canary_is_rejected_before_replay(
    task: Path, local_dg: DeepGym, executions: list[str], linked: str
) -> None:
    path = task / linked
    other = path.with_name('other')
    path.rename(other)
    path.symlink_to(other, target_is_directory=other.is_dir())
    check = controls_check(HarborEnvironment.from_dir(task), task, local_dg, 1)
    assert check and check.status == 'fail' and linked in check.details
    assert executions == []


@pytest.mark.skipif(os.geteuid() == 0, reason='root lists any folder')
@pytest.mark.parametrize('shut', ['validation', 'validation/canaries'])
def test_an_unreadable_canary_folder_fails_without_running_scripts(
    task: Path, local_dg: DeepGym, executions: list[str], shut: str
) -> None:
    # On Python 3.14 the canaries of an unreadable validation/ read as missing, and a task
    # whose canary earns reward passed QA.
    (task / 'validation/canaries/attempt.sh').write_text('echo right > answer.txt')
    env = HarborEnvironment.from_dir(task)
    (task / shut).chmod(0)
    try:
        check = controls_check(env, task, local_dg, 1)
    finally:
        (task / shut).chmod(0o755)
    assert check is not None
    details = 'validation/canaries could not be read: Permission denied'
    assert (check.status, check.details) == ('fail', details)
    assert executions == []
