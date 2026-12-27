"""A grader that resumes the agent's machine finds /logs/artifacts as the agent left it. It checks
the folder as it does the work directory, before the tests are there: a link that the tests must not
follow is refused, and so is a folder that was moved. Where a link may lead is tested in
test_harbor_link_places.py."""

from __future__ import annotations

import shlex
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from deepgym import DeepGym
from deepgym.harbor import snapshot
from deepgym.sandboxes import ExecResult
from deepgym.session import _standalone
from tests.harbor_folder_support import FOLDER, failing
from tests.test_harbor_isolation import _index
from tests.test_harbor_snapshot import Service, _task, snapshot_service  # noqa: F401

FOLDERS = ('app/results', 'tests', 'logs/artifacts', 'logs/verifier', 'data/out', 'home')


def _checked(root: Path, monkeypatch: pytest.MonkeyPatch, real: str) -> tuple[int, str]:
    """Run take_over's command in a shell, with *root* for the sandbox's / and without its change
    of owner. *real* is where the folder was when the agent started."""

    def standalone(helper: str, *args: str) -> str:
        source, moved = (shlex.quote(f'\nROOT = {place!r}\n')[1:-1] for place in ('/', str(root)))
        command = _standalone(helper, *args)
        assert source in command
        return command.replace(source, moved)

    monkeypatch.setattr(snapshot, '_standalone', standalone)
    monkeypatch.setattr(snapshot, 'OUTPUT_DIR', str(root / 'logs/artifacts'))
    monkeypatch.setattr(snapshot, '_take_over', lambda quoted: 'true')
    commands: list[str] = []
    snapshot.take_over(
        SimpleNamespace(
            workdir=str(root / 'app'),
            output_dir=str(root / real),
            _finish_restore=lambda command, target: commands.append(command),
        )
    )
    ran = subprocess.run(['sh', '-c', *commands], capture_output=True, text=True, timeout=60)
    return ran.returncode, ran.stdout + ran.stderr


@pytest.fixture
def root(tmp_path: Path) -> Path:
    for name in FOLDERS:
        (tmp_path / name).mkdir(parents=True)
    (tmp_path / 'app/answer.txt').write_text('42')
    return tmp_path.resolve()


@pytest.mark.parametrize(
    ('link', 'target', 'why'),
    [
        ('answer.txt', '/tests/expected.txt', 'answer.txt leads into '),
        ('sub/reward', '/logs/verifier/reward.txt', 'sub/reward leads into '),
        ('results', '/home', 'results leads to the folder '),
        ('answer.txt', '/app/answer.txt', None),
        ('results', '/app/results', None),
        ('latest', 'v1.txt', None),
    ],
)
def test_links_in_the_folder_lead_no_further_than_those_in_the_work_directory(
    root: Path, monkeypatch: pytest.MonkeyPatch, link: str, target: str, why: str | None
) -> None:
    path = root / 'logs/artifacts' / link
    path.parent.mkdir(exist_ok=True)
    path.symlink_to(target)

    code, said = _checked(root, monkeypatch, 'logs/artifacts')

    assert (code == 0) is (why is None), said
    if why:
        assert f'such as {root}/logs/artifacts/{why}' in said


@pytest.mark.parametrize('target', ['tests', 'tests/expected.txt', 'app/results'])
def test_a_folder_that_became_a_link_is_refused(
    root: Path, monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    (root / 'logs/artifacts').rmdir()
    (root / 'logs/artifacts').symlink_to(root / target)  # Nothing is in tests/ yet.
    code, said = _checked(root, monkeypatch, 'logs/artifacts')
    assert code == 1 and said == f'{root}/logs/artifacts was moved or replaced by a link\n'


def test_a_folder_that_is_gone_is_no_fault(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (root / 'logs/artifacts').rmdir()
    assert _checked(root, monkeypatch, 'logs/artifacts') == (0, '')


def test_a_link_of_the_image_is_followed_and_what_is_there_is_checked(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (root / 'logs/artifacts').rmdir()
    (root / 'logs/artifacts').symlink_to(root / 'data/out')
    assert _checked(root, monkeypatch, 'data/out') == (0, '')
    (root / 'data/out/answer.txt').symlink_to('/tests/expected.txt')
    code, said = _checked(root, monkeypatch, 'data/out')
    assert code == 1 and f'such as {root}/data/out/answer.txt leads into ' in said


@pytest.mark.parametrize('strict', [True, False], ids=['strict mode', 'default mode'])
def test_a_resumed_grader_checks_the_folder_before_the_tests_are_there(
    tmp_path: Path, service: Service, monkeypatch: pytest.MonkeyPatch, strict: bool
) -> None:
    service.strict = strict
    if not strict:
        monkeypatch.delenv('DEEPGYM_HARBOR_STRICT')
    env = _task(tmp_path / 'right')
    assert DeepGym(mode='e2b').run(env, 'true').passed
    checked = _index(service.grader, f'realpath {FOLDER}')
    assert checked < _index(service.grader, 'tar -xzf /opt/deepgym-harbor/tests.tgz')
    assert f'chown -hR 0:0 {FOLDER}' in service.grader.commands[checked]

    refusal = f'Refusing 1 link(s) the tests could follow from {FOLDER}, such as {FOLDER}/answer'
    failing(service.grader, f'realpath {FOLDER}', ExecResult(1, refusal))
    result = DeepGym(mode='e2b').run(env, 'true')
    assert (result.score, result.error_type) == (0.0, 'policy_sandbox_failure')
    assert refusal in result.output
