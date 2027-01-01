"""A write_file to a path that no file can have, as it has a null byte or is too long: the agent is
told before anything is sent, and its episode goes on. Any other text may have a null byte."""

from __future__ import annotations

import json
import sys
import types
from collections.abc import Iterator
from pathlib import Path

import pytest

from deepgym import DeepGym, MultiTurnEnvironment
from deepgym.console import record_episode
from deepgym.console.episode_store import EpisodeStore
from deepgym.exceptions import ActionError
from deepgym.factory.check import check_env
from deepgym.factory.scaffold import scaffold
from deepgym.models import Action
from deepgym.qa.controls import controls_check
from deepgym.qa.outage import QAClient
from deepgym.registry import load_environment_dir
from deepgym.session import LocalBackend, Session
from tests.local_box import local_box_backend
from tests.test_integrations_verl_tool import _rollout, verl  # noqa: F401 - the stand-in verl
from tests.trace_samples import graded_trace

NO_FILE = 'a\0b.txt'
WHY = 'write_file needs a relative path without ".." or a null byte'
ODD = Action(action_type='write_file', path=NO_FILE, content='x')
RIGHT = [
    Action(action_type='bash', path=NO_FILE, content='true\0'),
    Action(action_type='write_file', path='answer.txt', content='4\0'),
    Action(action_type='done', content='It is 4\0'),
]
EPISODE = json.dumps([action.model_dump() for action in (*RIGHT, ODD)])
ENV = MultiTurnEnvironment(
    task='t',
    max_steps=3,
    final_verifier_code="""import json, os
from pathlib import Path
found = {path.name: path.read_text() for path in Path().iterdir()}
right = found == {'answer.txt': '4\\0'} and Path(os.environ['DEEPGYM_FINAL_REPLY']).read_text()
print(json.dumps({'score': float(right == 'It is 4\\0'), 'passed': right == 'It is 4\\0'}))
""",
)


@pytest.fixture(params=['local', 'sandbox'])
def opened(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[Session, list[dict[str, str]]]]:
    """A session, and what has been sent to its sandbox so far."""
    backend, sent = LocalBackend(), []
    if request.param == 'sandbox':
        backend, box = local_box_backend(tmp_path, monkeypatch)
        sent = box.envs
    with Session(ENV, backend) as session:
        session.start()
        yield session, sent


@pytest.mark.parametrize('path', [NO_FILE, 'a.txt\0', 'a\0b/c.txt', 'notes/a\0.txt', '\0'])
def test_the_agent_is_told_and_its_episode_goes_on(
    opened: tuple[Session, list[dict[str, str]]], path: str
) -> None:
    """The refused write is none of its three steps."""
    session, sent = opened
    before = len(sent)

    with pytest.raises(ActionError) as refused:
        session.step(ODD.model_copy(update={'path': path}))
    assert (str(refused.value), len(sent)) == (WHY, before)

    for action in RIGHT:
        session.step(action)
    result = session.score()
    assert (result.score, result.error_type, result.truncated) == (1.0, None, False)


@pytest.mark.parametrize('folders', [30, 2_000], ids=['too-long', 'too-long-to-be-sent'])
def test_the_agent_is_told_of_a_path_that_is_too_long(
    opened: tuple[Session, list[dict[str, str]]], folders: int
) -> None:
    """It is the bytes that count: the shorter one has 3,005 characters."""
    session, sent = opened
    before = len(sent)

    with pytest.raises(ActionError, match='^Failed to write é.*File name too long'):
        session.step(ODD.model_copy(update={'path': f'{"é" * 99}/' * folders + 'a.txt'}))

    assert (session.done, len(sent)) == (False, before)


@pytest.mark.skipif(sys.platform != 'linux', reason='another system takes other lengths')
@pytest.mark.parametrize('opened', ['sandbox'], indirect=True)
def test_the_longest_path_is_written(opened: tuple[Session, list[dict[str, str]]]) -> None:
    """The work directory in front of it counts too. With one letter more, nothing is sent."""
    session, sent = opened
    before = len(sent)
    room = 4095 - len(f'{session._backend._workdir}/')
    folders, letters = divmod(room - 1, 100)
    path = f'{"x" * 99}/' * folders + 'x' * (letters + 1)

    with pytest.raises(ActionError, match='File name too long'):
        session.step(ODD.model_copy(update={'path': f'{path}x'}))
    assert len(sent) == before

    seen = session.step(ODD.model_copy(update={'path': path})).observation
    assert (len(path), seen.content) == (room, f'wrote {path}')


@pytest.mark.skipif(sys.platform != 'linux', reason='a Mac takes no such name')
def test_a_starting_file_keeps_a_name_that_is_no_utf_8(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Linux gives a byte of an old name as half a character. A gym with such a file starts."""
    backend, _ = local_box_backend(tmp_path, monkeypatch)
    env = ENV.model_copy(update={'files': {'caf\udce9.txt': 'coffee'}})
    with Session(env, backend) as session:
        session.start()
        seen = session.step(Action(action_type='bash', content='cat caf*')).observation
    assert seen.content == 'coffee'


def test_a_rollout_of_verl_goes_on_too(
    verl: types.ModuleType,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(verl, 'load_environment', lambda name, variant=0: ENV)

    _, output, (said, *_) = _rollout(verl, [action.model_dump() for action in (ODD, *RIGHT)])

    assert (said, output.reward_score) == (WHY, 1.0)


def test_a_run_that_an_older_version_let_such_a_path_end_is_read(tmp_path: Path) -> None:
    trace = graded_trace()
    command, write, done = trace.steps
    old = (command, write.model_copy(update={'action': ODD, 'applied': True}), done)
    database = tmp_path / 'console.db'
    episode = record_episode(trace.model_copy(update={'steps': old}), db_path=database)

    stored = EpisodeStore(database).get(episode)

    assert [frame.action.path for frame in stored.frames if frame.action] == [None, NO_FILE, None]
    assert stored.trace.steps[1].action.path == NO_FILE


@pytest.mark.parametrize(
    ('kind', 'status'),
    [('must_pass', 'fail'), ('must_fail', 'fail'), ('must_zero', 'inconclusive')],
)
def test_qa_says_what_is_wrong_with_such_a_control(
    tmp_path: Path, local_dg: DeepGym, kind: str, status: str
) -> None:
    folder = scaffold('env', 'multi-turn', tmp_path)
    (folder / 'controls' / kind).mkdir(exist_ok=True)
    (folder / 'controls' / kind / 'odd.json').write_text(EPISODE)

    check = controls_check(load_environment_dir(folder), folder, QAClient(local_dg), runs=1)

    assert check.status == status
    assert f'{kind}/odd.json is not an episode like reference_actions.json: {WHY}' in check.details


def test_a_reference_with_such_a_path_does_not_load(tmp_path: Path, local_dg: DeepGym) -> None:
    folder = scaffold('env', 'multi-turn', tmp_path)
    (folder / 'reference_actions.json').write_text(EPISODE)

    (load,) = (check for check in check_env(folder, local_dg) if check.name == 'load')

    assert (load.status, load.details) == ('fail', f'reference_actions.json: {WHY}')
