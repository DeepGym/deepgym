"""Where Harbor graders run the link check (harbor/workdir_links.py): once root owns the
agent's whole work directory and before the tests are staged, on a snapshot (for a root agent
or not) and on an archive of the work directory, with the grader's folders. The fakes record
each command; the last test runs the one a snapshot grader records."""

import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from deepgym.harbor import HarborTask
from deepgym.harbor.grading import grade
from deepgym.harbor.snapshot import take_over
from deepgym.harbor.task import HARNESS_PATHS, HarborArtifact
from deepgym.sandbox import ExecutionResult
from deepgym.sandboxes import ExecResult
from deepgym.session import SandboxBackend, _standalone
from tests.test_harbor import HELLO
from tests.test_harbor_grading_isolation import _STAGE, _WORKDIR, _snapshot, _stops
from tests.test_harbor_isolation import _PASS, _RUN_TESTS, _WORKSPACE, _box, _index, _inner
from tests.test_sandboxes import FakeSandbox

_REASON = 'Refusing 1 link(s) the tests could follow from /app'


def _command(workdir: str) -> str:
    """The check a Harbor grader runs on *workdir*."""
    return _standalone('harbor/workdir_links.py', workdir, workdir, *HARNESS_PATHS)


def _checks(box: FakeSandbox) -> list[int]:
    """Where in *box*'s commands the links were checked."""
    return [i for i, command in enumerate(box.commands) if _command('/app') in _inner(command)]


def _grade(kind: str, grader: FakeSandbox, **update: object) -> ExecutionResult:
    """Grade the hello task's submission on *grader*: from a snapshot of a non-root agent
    (uid 1001) or a root one, or from an archive of its work directory."""
    task = HarborTask.from_dir(HELLO).model_copy(update=update)
    if kind == 'archive':
        return grade(grader, task, _WORKSPACE, '/app')
    agent = 'root' if kind == 'root snapshot' else 'builder'
    return grade(grader, task, b'', '/app', snapshot=_snapshot(agent))


@pytest.mark.parametrize(
    ('kind', 'check'),
    [
        ('snapshot', _command('/app')),
        ('root snapshot', _command('/app')),
        ('archive', f'{_command("/app")}; status=$?'),
    ],
    ids=['snapshot', 'root snapshot', 'archive'],
)
def test_grader_checks_links_once_root_owns_the_workdir(kind: str, check: str) -> None:
    grader = _box(_PASS, _WORKDIR)

    assert _grade(kind, grader).verifier_result.score == 1.0

    (checked,) = _checks(grader)
    assert f'chmod -R a-st /app && {check}' in _inner(grader.commands[checked])
    assert checked < _index(grader, _STAGE)
    assert kind != 'snapshot' or _stops(grader)[0] < checked


@pytest.mark.parametrize('kind', ['snapshot', 'archive'])
def test_a_refused_link_scores_zero(kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
    grader = _box(_PASS, _WORKDIR)
    real = grader.exec

    def exec_(command: str, **kwargs: object) -> ExecResult:
        if _command('/app') in _inner(command):
            return ExecResult(1, f'{_REASON}, such as /app/answer.txt leads into /tests')
        return real(command, **kwargs)

    monkeypatch.setattr(grader, 'exec', exec_)
    verdict = _grade(kind, grader).verifier_result

    assert (verdict.score, verdict.error_type) == (0.0, 'policy_sandbox_failure')
    assert _REASON in (verdict.details or '')
    assert not any(_STAGE in c or _RUN_TESTS in c for c in grader.commands)


@pytest.mark.parametrize(
    'update',
    [{'artifacts': (HarborArtifact(source='hello.txt'),)}, {'verifier_docker_image': 'grader'}],
    ids=['artifacts', 'dedicated'],
)
def test_a_grader_of_declared_files_has_no_links_to_check(update: dict[str, object]) -> None:
    """Their transfer skips links (harbor/artifacts.py)."""
    grader = _box(_PASS)

    assert _grade('archive', grader, **update).verifier_result.score == 1.0
    assert not _checks(grader)


def test_a_shared_tmp_workdir_keeps_its_owner_but_not_its_links() -> None:
    box = _box(workdir='/tmp')
    backend = SandboxBackend(box, '/tmp', allow_tmp=True)

    take_over(backend)

    ran = _inner(box.commands[-1])
    assert ran.startswith(f'{_command("/tmp")} && if [ -e /logs/artifacts ]')
    assert 'chown -hR 0:0 /tmp' not in ran


# Links Claude Code and Codex leave outside the work directory, owned by the agent's user.
_CLI_LINKS = {
    'tmp/claude-{uid}/-app/7d1c/tasks/a1.output': '/home/worker/.claude/projects/a1.jsonl',
    'home/worker/.codex/tmp/arg0/codex-arg0x1/apply_patch': '/opt/deepgym-cli-1/codex',
}


def _snapshot_check(root: Path) -> subprocess.CompletedProcess[str]:
    """Run the link check that a snapshot grader of a non-root agent records, as that agent's
    user, with the check's root moved to the stand-in *root*."""
    account = ('getent passwd', f'{os.getuid()}:{os.getgid()}:/home/worker')
    box = _box(account)
    take_over(SandboxBackend(box, '/app', vm_user='worker'))
    words = shlex.split(_inner(box.commands[-1]))
    source, checked, workdir, *rest = words[words.index('-c') + 1 : words.index('if') - 1]
    assert checked == workdir
    moved = source.replace("\nROOT = '/'\n", f'\nROOT = {str(root)!r}\n')
    assert moved != source
    app = f'{root}{workdir}'
    command = [sys.executable, '-I', '-S', '-c', moved, app, app, *rest]
    return subprocess.run(command, capture_output=True, text=True, timeout=60, check=False)


@pytest.mark.parametrize(
    ('links', 'status'),
    [(_CLI_LINKS, 0), ({'app/checks': '/tests'}, 1)],
    ids=['cli links outside', 'workdir link to the tests folder'],
)
def test_the_snapshot_check_covers_what_the_tests_reach_through_the_workdir(
    tmp_path: Path, links: dict[str, str], status: int
) -> None:
    """/tests is there and empty when the check runs; the tests are staged in it after."""
    root = tmp_path.resolve()
    for folder in ('app', 'tests', 'home/worker/.claude/projects'):
        (root / folder).mkdir(parents=True, exist_ok=True)
    (root / 'home/worker/.claude/projects/a1.jsonl').touch()
    for name, target in links.items():
        link = root / name.format(uid=os.getuid())
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(target)

    checked = _snapshot_check(root)

    assert checked.returncode == status, checked.stderr
