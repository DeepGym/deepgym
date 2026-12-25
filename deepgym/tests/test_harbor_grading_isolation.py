"""What a Harbor grader does before the tests run: a grader resumed from a snapshot stops
every process of an agent user that isn't root, and every grader stages the tests where
only root can read them. The fakes record each command; E2B runs are in the live checks."""

import pytest

from deepgym.harbor import HarborTask
from deepgym.harbor.grading import grade
from deepgym.harbor.snapshot import Snapshot
from deepgym.harbor.task import HarborArtifact
from deepgym.sandboxes import ExecResult
from deepgym.session import SandboxBackend
from tests.test_harbor import HELLO
from tests.test_harbor_isolation import _PASS, _RUN_TESTS, _WORKSPACE, _box, _index, _inner
from tests.test_sandboxes import _SEALED_NEEDLE, FakeSandbox

_STOP = "sh -c 'kill -9 -1'"
"""What the stop of the agent's processes runs as the agent's user (in a command _inner
unwraps)."""
_STAGE = 'tar -xzf /opt/deepgym-harbor/tests.tgz'
_WORKDIR = ('realpath -- /app', '/app')


def _snapshot(user: str) -> Snapshot:
    """A snapshot of an agent that ran in the VM as the image account *user*, uid 1001
    unless it is root."""
    agent = _box(('getent passwd', '1001:1001:/home/builder'))
    return Snapshot('saved:tag', SandboxBackend(agent, '/app', vm_user=user))


def _stops(box: FakeSandbox) -> list[int]:
    """Where in *box*'s commands the agent's processes were stopped."""
    return [i for i, command in enumerate(box.commands) if _STOP in _inner(command)]


def _assert_root_only(box: FakeSandbox) -> None:
    """*box* unpacked the tests into a folder only root can enter, then took every other
    user's access to all of it away."""
    staged = _inner(box.commands[_index(box, _STAGE)])
    assert f'chmod 700 /tests && {_STAGE}' in staged
    assert staged.endswith('chmod +x /tests/test.sh && chmod -R go-rwx /tests')


def test_snapshot_grader_stops_a_non_root_agent_first() -> None:
    grader = _box(_PASS, _WORKDIR)

    result = grade(grader, HarborTask.from_dir(HELLO), b'', '/app', snapshot=_snapshot('builder'))

    assert result.verifier_result.score == 1.0
    stops = _stops(grader)
    assert len(stops) == 1 and '--reuid=1001' in grader.commands[stops[0]]
    # Once the PATH it runs on is proven root's, and before the grader checks and takes over
    # the work directory and stages the tests.
    path, moved = _index(grader, _SEALED_NEEDLE), _index(grader, _WORKDIR[0])
    assert path < stops[0] < moved < _index(grader, _STAGE) < _index(grader, _RUN_TESTS)
    _assert_root_only(grader)


def test_snapshot_grader_leaves_a_root_agent_running() -> None:
    """Root's kill would end every process, the grader's too: default mode trusts it."""
    grader = _box(_PASS, _WORKDIR)

    result = grade(grader, HarborTask.from_dir(HELLO), b'', '/app', snapshot=_snapshot('root'))

    assert result.verifier_result.score == 1.0 and not _stops(grader)
    _assert_root_only(grader)


def test_an_agent_process_left_after_the_stop_scores_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    grader = _box(_PASS, _WORKDIR)
    real = grader.exec

    def exec_(command: str, **kwargs: object) -> ExecResult:
        if _STOP in _inner(command):
            return ExecResult(1, 'Agent process survived its stop; grading is unsafe')
        return real(command, **kwargs)

    monkeypatch.setattr(grader, 'exec', exec_)
    result = grade(grader, HarborTask.from_dir(HELLO), b'', '/app', snapshot=_snapshot('builder'))

    verdict = result.verifier_result
    assert (verdict.score, verdict.error_type) == (0.0, 'policy_sandbox_failure')
    assert 'survived its stop' in (verdict.details or '')
    assert not any(_STAGE in c or _RUN_TESTS in c for c in grader.commands)
    assert grader.deleted


@pytest.mark.parametrize(
    'update',
    [
        {},
        {'artifacts': (HarborArtifact(source='hello.txt'),)},
        {'verifier_docker_image': 'grader'},  # its own image: tests staged before the restore
    ],
    ids=['workdir', 'artifacts', 'dedicated'],
)
def test_archive_grader_stops_nothing(update: dict[str, object]) -> None:
    """Its sandbox is fresh: no process of the agent's runs there."""
    grader = _box(_PASS)

    result = grade(grader, HarborTask.from_dir(HELLO).model_copy(update=update), _WORKSPACE, '/app')

    assert result.verifier_result.score == 1.0 and not _stops(grader)
    _assert_root_only(grader)
