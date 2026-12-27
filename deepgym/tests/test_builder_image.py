"""``deepgym build --image``: the gym runs in an image that has the packages of its code."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from deepgym.core import DeepGym
from deepgym.factory import builder_start
from deepgym.factory.build_store import load_builds
from deepgym.factory.builder import build
from deepgym.factory.builder_gate import gate_build
from deepgym.factory.builder_source import AgentRefusedError
from deepgym.factory.builder_start import NotReadyError, check_ready
from deepgym.factory.scaffold import scaffold
from deepgym.qa import QAOptions, run_qa
from deepgym.sandboxes.docker import DockerContainer
from tests.test_builder_request import _agent_that

_WRITES_A_GYM = """
from deepgym.factory.scaffold import scaffold
scaffold('cents', 'function', Path('envs'))
Path('SOURCE.md').write_text('Made up.')
"""


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """The gate's client where Docker runs. No test starts a container."""
    made = Mock()
    monkeypatch.setattr('sys.platform', 'darwin')
    monkeypatch.setattr(builder_start, 'qa_client', lambda mode: made)
    monkeypatch.setattr(DockerContainer, 'available', lambda: True)
    return made


@pytest.mark.parametrize('works', [True, False])
def test_the_image_is_tried_before_the_session(client: Mock, works: bool) -> None:
    client.run.return_value = Mock(has_verdict=works, output='no python3 in it')

    if works:
        assert check_ready('codex', 'docker', 'my-packages') == ''
    else:
        with pytest.raises(NotReadyError, match='in the image my-packages: no python3 in it'):
            check_ready('codex', 'docker', 'my-packages')

    (env, answer), _ = client.run.call_args
    assert (env.image, answer) == ('my-packages', '')
    # The provider's own trial knows it too, and so needs no other image on this machine.
    ((tried,), _) = client.try_provider.call_args
    assert tried.image == 'my-packages'


@pytest.mark.usefixtures('bare_host')
@pytest.mark.parametrize(
    ('mode', 'given', 'in_shell', 'used'),
    [
        ('docker', 'mine', 'theirs', 'mine'),
        ('docker', None, 'theirs', 'theirs'),
        ('docker', None, '', None),  # Set to nothing is not set.
        ('e2b', None, 'theirs', None),  # A mode that does not read that variable.
        ('e2b', 'a-template', None, 'a-template'),
    ],
)
def test_the_gate_and_the_record_get_the_image(
    mode: str,
    given: str | None,
    in_shell: str | None,
    used: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    builds_dir: Path,
) -> None:
    if in_shell is not None:
        monkeypatch.setenv('DEEPGYM_CONTAINER_IMAGE', in_shell)
    gate = Mock(side_effect=ValueError('far enough'))
    monkeypatch.setattr('deepgym.factory.builder.gate_build', gate)
    library = Path(__file__).resolve().parents[1] / 'src'
    _agent_that(f'sys.path.insert(0, {str(library)!r}){_WRITES_A_GYM}', tmp_path, monkeypatch)

    with pytest.raises(ValueError, match='far enough'):
        build('source', 'claude', tmp_path / 'out', headless=True, mode=mode, image=given)

    assert gate.call_args.kwargs['image'] == used
    (record,) = load_builds(builds_dir)
    again = record.arguments(headless=True)
    assert record.image == used and (['--image', used] == again[-2:]) == bool(used)


@pytest.mark.parametrize(
    ('mode', 'image', 'why'),
    [('local', 'mine', '--image needs a sandbox'), ('docker', '', '--image has no name')],
)
def test_an_image_that_no_gym_can_run_in_is_refused(
    tmp_path: Path, mode: str, image: str, why: str
) -> None:
    with pytest.raises(AgentRefusedError, match=why):
        build(str(tmp_path), 'claude', None, headless=True, mode=mode, image=image)


@pytest.mark.parametrize('named', [{}, {'image': 'another'}])
def test_the_gate_writes_the_image_into_the_gym(tmp_path: Path, named: dict[str, str]) -> None:
    """So it runs there for everybody, without a variable in their shell."""
    gym, note = scaffold('cents', 'function', tmp_path / 'envs'), tmp_path / 'SOURCE.md'
    note.write_text('Made up.')
    metadata = json.loads((gym / 'metadata.json').read_text())
    (gym / 'metadata.json').write_text(json.dumps({**metadata, **named}))

    report = gate_build(gym, 'local', note, image='registry.example.com/my-packages:1')

    written = json.loads((gym / 'metadata.json').read_text())
    assert written == {**metadata, 'image': 'registry.example.com/my-packages:1'}
    assert {c.name: c.status for c in report.checks}['metadata'] == 'pass'


@pytest.mark.parametrize('broken', ['{', '[]'])
def test_a_metadata_file_that_cannot_be_read_is_left_for_the_checks(
    tmp_path: Path, broken: str
) -> None:
    gym, note = scaffold('cents', 'function', tmp_path / 'envs'), tmp_path / 'SOURCE.md'
    (gym / 'metadata.json').write_text(broken)

    report = gate_build(gym, 'local', note, image='mine')

    assert report.status == 'fail' and (gym / 'metadata.json').read_text() == broken


def test_a_gym_with_an_image_says_so_where_no_image_is_used(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    """Whoever got it from somebody else does not know that, and has no such package here."""
    gym = scaffold('example', 'repo-patch', tmp_path)
    code = gym / 'repo/amounts.py'
    code.write_text(f'{code.read_text()}\nimport absent_one\n')
    metadata = json.loads((gym / 'metadata.json').read_text())
    (gym / 'metadata.json').write_text(json.dumps({**metadata, 'image': 'my-packages'}))

    packages, *_ = run_qa(gym, local_dg, QAOptions(reruns=1)).checks

    assert (packages.name, packages.status) == ('packages_installed', 'fail')
    assert packages.details.endswith(
        'not the project. The gym names the image my-packages, which --mode local does not use: '
        'pass the --mode that it was built with'
    )
