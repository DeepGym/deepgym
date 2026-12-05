"""The environment's name reaches nothing the agent can read in its sandbox: not the files
it starts with, nor any command, path, variable or upload a session hands a provider."""

import contextlib
import json
import shutil
from collections.abc import Callable, Mapping
from pathlib import Path

import pytest

from deepgym import DeepGym, Environment, MultiTurnEnvironment
from deepgym.cli_runtime import CLI_EGRESS_HOSTS
from deepgym.exceptions import VerifierError
from deepgym.models import Action
from deepgym.registry import load_environment_dir
from deepgym.sandboxes import ExecResult
from deepgym.session import SandboxBackend, Session
from tests.test_sandboxes import _USERS, FakeSandbox, _daytona_client

NAME = 'zz-unlisted-env-7f3c'


class RecordingSandbox(FakeSandbox):
    """A fake sandbox that keeps, as text, everything a session hands it."""

    def __init__(self, network_blocked: bool) -> None:
        super().__init__(network_blocked, answers=[_USERS])
        self.handed: list[str] = []

    def exec(
        self,
        command: str,
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout: int | None = None,
    ) -> ExecResult:
        self.handed += [command, str(cwd), json.dumps(env)]
        return super().exec(command, cwd=cwd, env=env, timeout=timeout)

    def upload(self, content: bytes, path: str) -> None:
        self.handed += [path, content.decode('utf-8', 'replace')]
        super().upload(content, path)


def _env_folder(parent: Path, kind: str) -> Path:
    """An env folder of *kind* holding a page for the agent, its approval (which names it),
    a reference solution in each form and a must_pass control."""
    (parent / '_checks.py').write_text('')
    folder = parent / NAME
    folder.mkdir()
    (folder / 'task.md').write_text('Sign up.')
    (folder / 'verifier.py').write_text('print(1.0)')
    (folder / 'metadata.json').write_text(json.dumps({'type': kind}))
    (folder / 'form.html').write_text('<form></form>')
    (folder / 'approval.json').write_text(json.dumps({'environment': NAME}))
    for reference in ('reference_solution.py', 'reference_solution.diff', 'reference_solution.jq'):
        (folder / reference).write_text('ANSWER = 42')
    (folder / 'controls' / 'must_pass').mkdir(parents=True)
    (folder / 'controls' / 'must_pass' / 'right.json').write_text('["right"]')
    return folder


@pytest.fixture()
def disk_ignores_case(tmp_path: Path) -> None:
    """Skip unless the disk under *tmp_path* takes a name in any case."""
    (tmp_path / 'case').touch()
    if not (tmp_path / 'CASE').exists():
        pytest.skip('needs a disk that ignores case, as macOS has by default')


def test_a_computer_use_folder_keeps_its_approval_and_references_from_the_agent(
    tmp_path: Path,
) -> None:
    """approval.json names the environment and who approved it, and a reference file is a
    right answer: the agent starts with the folder's other files, as in a multi-turn one."""
    env = load_environment_dir(_env_folder(tmp_path, 'computer-use'))

    assert env.files == {'form.html': '<form></form>'}


@pytest.mark.parametrize('kind', ['computer-use', 'multi-turn'])
@pytest.mark.parametrize(
    ('alias', 'target'),
    [
        ('hint.py', 'reference_solution.py'),
        ('notes.json', 'approval.json'),
        ('check.py', 'verifier.py'),
        ('right.json', 'controls/must_pass/right.json'),
    ],
)
@pytest.mark.parametrize('link', [Path.symlink_to, Path.hardlink_to], ids=['link', 'hard link'])
def test_a_file_kept_from_the_agent_stays_out_under_another_name(
    tmp_path: Path, kind: str, alias: str, target: str, link: Callable[[Path, Path], None]
) -> None:
    folder = _env_folder(tmp_path, kind)
    link(folder / alias, folder / target)

    assert load_environment_dir(folder).files == {'form.html': '<form></form>'}


def test_a_file_named_controls_stays_out(tmp_path: Path) -> None:
    folder = _env_folder(tmp_path, 'multi-turn')
    shutil.rmtree(folder / 'controls')
    (folder / 'controls').write_text('["right"]')

    assert load_environment_dir(folder).files == {'form.html': '<form></form>'}


@pytest.mark.usefixtures('disk_ignores_case')
@pytest.mark.parametrize('kind', ['computer-use', 'multi-turn'])
@pytest.mark.parametrize(
    ('alias', 'target'),
    [
        ('hint.py', 'REFERENCE_SOLUTION.PY'),
        ('notes.json', 'Approval.json'),
        ('check.py', 'Verifier.py'),
    ],
)
def test_a_link_to_a_file_kept_from_the_agent_in_another_case_stays_out(
    tmp_path: Path, kind: str, alias: str, target: str
) -> None:
    folder = _env_folder(tmp_path, kind)
    (folder / alias).symlink_to(target)

    assert load_environment_dir(folder).files == {'form.html': '<form></form>'}


@pytest.mark.usefixtures('disk_ignores_case')
@pytest.mark.parametrize('kind', ['computer-use', 'multi-turn'])
def test_files_kept_from_the_agent_named_in_another_case_stay_out(
    tmp_path: Path, kind: str
) -> None:
    """Such a disk gives the loader Verifier.py as verifier.py: the agent never gets it."""
    folder = _env_folder(tmp_path, kind)
    (folder / 'verifier.py').rename(folder / 'Verifier.py')
    (folder / 'approval.json').rename(folder / 'Approval.json')
    (folder / 'Reference_Actions.json').write_text('[{"action_type": "done"}]')

    env = load_environment_dir(folder)

    assert env.files == {'form.html': '<form></form>'}
    assert env.reference_actions  # read as reference_actions.json


def _with_grader_lib(folder: Path, saved_as: str = 'grader_lib.py') -> Path:
    """Give multi-turn *folder* the support file grader_lib.py, saved as *saved_as*."""
    metadata = {'type': 'multi-turn', 'support_files': ['grader_lib.py']}
    (folder / 'metadata.json').write_text(json.dumps(metadata))
    (folder / saved_as).write_text('GRADER_SECRET = 1\n')
    return folder


@pytest.mark.parametrize('link', [Path.symlink_to, Path.hardlink_to], ids=['link', 'hard link'])
def test_a_support_file_stays_out_under_another_name(
    tmp_path: Path, link: Callable[[Path, Path], None]
) -> None:
    folder = _with_grader_lib(_env_folder(tmp_path, 'multi-turn'))
    link(folder / 'hint.py', folder / 'grader_lib.py')

    assert load_environment_dir(folder).files == {'form.html': '<form></form>'}


@pytest.mark.usefixtures('disk_ignores_case')
@pytest.mark.parametrize(
    ('saved_as', 'linked_as'),
    [('grader_lib.py', 'GRADER_LIB.py'), ('Grader_Lib.py', None)],
    ids=['link in another case', 'saved in another case'],
)
def test_a_support_file_named_in_another_case_stays_out(
    tmp_path: Path, saved_as: str, linked_as: str | None
) -> None:
    folder = _with_grader_lib(_env_folder(tmp_path, 'multi-turn'), saved_as)
    if linked_as:
        (folder / 'notes.py').symlink_to(linked_as)

    assert load_environment_dir(folder).files == {'form.html': '<form></form>'}


def test_a_hard_link_in_shared_to_a_kept_out_file_stays_out(tmp_path: Path) -> None:
    """A computer-use suite's _shared/ files reach every env's agent, but for those."""
    folder = _env_folder(tmp_path, 'computer-use')
    (tmp_path / '_shared').mkdir()
    (tmp_path / '_shared' / 'hint.py').hardlink_to(folder / 'reference_solution.py')
    (tmp_path / '_shared' / 'runtime.js').write_text('// for every env')

    assert load_environment_dir(folder).files == {
        '_shared/runtime.js': '// for every env',
        'form.html': '<form></form>',
    }


@pytest.mark.parametrize('online', [False, True], ids=['offline', 'cli egress'])
def test_a_session_hands_its_sandbox_nothing_that_names_the_environment(online: bool) -> None:
    box = RecordingSandbox(network_blocked=not online)
    env = MultiTurnEnvironment(
        name=NAME,
        task='t',
        files={'notes.txt': 'x', 'shop.db': b'\0\1'},
        setup_script='true',
        final_verifier_code='print(1.0)',
        cli_provider_egress=online,
    )
    session = Session(env, SandboxBackend(box))
    session.start()
    session.step(Action(action_type='bash', content='ls'))
    with contextlib.suppress(VerifierError):
        session.score()
    session.close()

    assert box.handed and not [item for item in box.handed if NAME in item]


@pytest.mark.parametrize('provider', ['docker', 'apple', 'modal', 'e2b'])
def test_a_provider_is_given_only_the_image_and_egress_hosts(
    monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    opened: list[tuple] = []

    def open_sandbox(*args: object) -> RecordingSandbox:
        opened.append(args)
        return RecordingSandbox(network_blocked=False)

    monkeypatch.setattr('deepgym.core.check_provider', lambda provider: None)
    monkeypatch.setattr('deepgym.core.open_sandbox', open_sandbox)
    env = MultiTurnEnvironment(name=NAME, task='t', image='python:3.12', cli_provider_egress=True)
    single = Environment(name=NAME, task='t', verifier_code='return 1.0', image='python:3.11')
    dg = DeepGym(mode=provider)

    dg.session(env).close()
    dg.open_sandbox(single)

    assert opened == [(provider, 'python:3.12', CLI_EGRESS_HOSTS), (provider, 'python:3.11')]


def test_daytona_is_given_nothing_that_names_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dg, client = _daytona_client(monkeypatch)

    with dg.session(MultiTurnEnvironment(name=NAME, task='t', files={'a.txt': 'x'})) as session:
        session.start()

    (box,) = client.boxes
    handed = [repr(box.params), *box.events, *box.uploads, *map(repr, box.uploads.values())]
    assert not [item for item in handed if NAME in item]
