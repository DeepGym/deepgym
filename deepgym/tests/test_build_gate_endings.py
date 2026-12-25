"""How a build ends on an error after the agent left its gym: the gym's fault is gate_failed,
the QA runner's is gate_not_run, whichever line of the gate raised it."""

import os
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import pytest

from deepgym.exceptions import SandboxDiedError, SandboxError
from deepgym.factory.builder_gate import deliver, gate_build
from deepgym.factory.scaffold import scaffold
from deepgym.qa.report import QACheck, QAReport
from tests.build_records import a_record
from tests.provider_outages import (  # noqa: F401
    CLIENTS,
    DOWN,
    SAID,
    Provider,
    no_sandbox,
    provider_fixture,
)

_FAILED = QAReport(
    environment='ledger', checks=[QACheck(name='reference_passes', status='fail', details='x')]
)


def _workspace(tmp_path: Path) -> Path:
    """A workspace as an agent leaves it: one gym under envs/ and a SOURCE.md."""
    workspace = tmp_path / 'output'
    (workspace / 'envs').mkdir(parents=True)
    scaffold('ledger', 'function', workspace / 'envs')
    (workspace / 'SOURCE.md').write_text('From commit 3a5f086, the pass@k fix.\n')
    return workspace


def _ending(spoil: Callable[[Path], None], tmp_path: Path, mode: str = 'local') -> tuple[str, str]:
    """Spoil a workspace, deliver and gate its gym as a build does, and return the status
    the build's record ends with and the error."""
    workspace = _workspace(tmp_path)
    spoil(workspace)
    with pytest.raises(Exception) as caught:
        gym = deliver(workspace, 'ledger')
        gate_build(gym, mode, gym.parent.parent / 'SOURCE.md')
    record = a_record(gym='ledger').stopped(caught.value, datetime.now(timezone.utc))
    return record.status, str(caught.value)


def _linked_source(workspace: Path) -> None:
    (workspace / 'SOURCE.md').unlink()
    (workspace / 'SOURCE.md').symlink_to(workspace.parent / 'notes.md')
    (workspace.parent / 'notes.md').write_text('Somewhere else.\n')


def _piped_source(workspace: Path) -> None:
    (workspace / 'SOURCE.md').unlink()
    os.mkfifo(workspace / 'SOURCE.md')


def _second_name_for_source(workspace: Path) -> None:
    os.link(workspace / 'SOURCE.md', workspace.parent / 'second-name.md')


def _support_file_outside(workspace: Path) -> None:
    (workspace / 'envs' / 'ledger' / 'metadata.json').write_text(
        '{"support_files": ["../../SOURCE.md"]}'
    )


def _unreadable_task(workspace: Path) -> None:
    (workspace / 'envs' / 'ledger' / 'task.md').chmod(0)


@pytest.mark.parametrize(
    ('spoil', 'said'),
    [
        (_linked_source, 'Could not copy the gym'),
        (_piped_source, 'must be a regular file'),
        (_second_name_for_source, 'must be a regular file'),
        (_support_file_outside, 'SOURCE.md'),
        pytest.param(
            _unreadable_task,
            'Could not copy the gym',
            marks=pytest.mark.skipif(os.geteuid() == 0, reason='root reads any file'),
        ),
    ],
    ids=[
        'SOURCE.md a link',
        'SOURCE.md a pipe',
        'SOURCE.md a second name',
        'support file outside the gym',
        'a file no one may read',
    ],
)
def test_a_gym_the_agent_left_unfit_ends_the_build_as_failed(
    spoil: Callable[[Path], None], said: str, tmp_path: Path
) -> None:
    status, error = _ending(spoil, tmp_path)

    assert (status, said in error) == ('gate_failed', True), error


def test_a_gym_its_own_verifier_changed_during_qa_ends_the_build_as_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def run_and_write(copy: Path, *_: object) -> QAReport:
        (copy / 'task.md').write_text('Rewritten while it was judged.\n')  # As --mode local can.
        return _FAILED

    monkeypatch.setattr('deepgym.factory.builder_gate.run_qa', run_and_write)

    status, error = _ending(lambda _: None, tmp_path)

    assert (status, 'changed during QA' in error) == ('gate_failed', True)


def test_a_qa_backend_that_cannot_start_ends_the_build_with_no_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_sdk(*, mode: str) -> None:
        raise ModuleNotFoundError("No module named 'modal'")

    monkeypatch.setattr('deepgym.factory.builder_gate.DeepGym', no_sdk)

    assert _ending(lambda _: None, tmp_path) == ('gate_not_run', "No module named 'modal'")


@pytest.mark.parametrize(
    ('error', 'status'),
    [
        (ValueError('a file of the gym the QA run could not use'), 'gate_failed'),
        (SandboxDiedError('the verifier ran the sandbox out of memory'), 'gate_failed'),
        (SandboxError('Cannot connect to the Docker daemon'), 'gate_not_run'),
        (ModuleNotFoundError("No module named 'daytona'"), 'gate_not_run'),
        (ConnectionError('Connection reset by peer'), 'gate_not_run'),
    ],
    ids=['the gym', 'a sandbox the gym stopped', 'no sandbox', 'no SDK', 'the network'],
)
def test_only_the_qa_backend_failing_during_qa_is_no_verdict(
    error: Exception, status: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*_: object) -> QAReport:
        raise error

    monkeypatch.setattr('deepgym.factory.builder_gate.run_qa', fail)

    assert _ending(lambda _: None, tmp_path) == (status, str(error))


@pytest.mark.parametrize('client', CLIENTS.values(), ids=CLIENTS)
def test_a_provider_with_no_sandbox_for_the_reference_ends_the_build_with_no_verdict(
    client: Callable[[pytest.MonkeyPatch], Exception],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    no_sandbox(monkeypatch, client(monkeypatch))

    status, error = _ending(lambda _: None, tmp_path, 'e2b')

    assert (status, error.endswith(SAID)) == ('gate_not_run', True)


@pytest.mark.parametrize('after', [4, 20, 40])
def test_a_provider_that_fails_later_does_so_too(
    after: int, tmp_path: Path, provider: Provider
) -> None:
    """In QA of the gym, or under the checks that the gate adds: its own shortcuts and mutants."""
    provider.fails, provider.after = DOWN, after

    assert _ending(lambda _: None, tmp_path) == ('gate_not_run', str(DOWN))
    assert provider.requests > after


def test_a_control_file_that_is_not_text_fails_the_gate(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    shortcut = workspace / 'envs' / 'ledger' / 'controls' / 'must_zero' / 'shortcut.py'
    shortcut.parent.mkdir(parents=True, exist_ok=True)
    shortcut.write_bytes(b'\xff\xfe not UTF-8\n')
    gym = deliver(workspace, 'ledger')

    report = gate_build(gym, 'local', gym.parent.parent / 'SOURCE.md')

    controls = next(check for check in report.checks if check.name == 'controls')
    assert (report.status, controls.status) == ('fail', 'fail')
    assert controls.details == (
        'controls/must_zero/shortcut.py could not be read: it is not UTF-8 text'
    )
