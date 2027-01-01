"""When ``deepgym build --repair GYM`` begins, what it says then, and why it does not."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import deepgym
from tests import repair_stand_in, test_builder
from tests.repair_stand_in import INPUT, Agent, answered, repaired, settled, verifier
from tests.test_answer_inputs import patch
from tests.test_factory import _cli
from tests.test_harbor_task_config import task_folder

pytestmark = test_builder.pytestmark  # The host's CLI homes are the test's, as there.
# The same fixtures, bound here so pytest finds them by name.
gym_fixture, gym = repair_stand_in.gym_fixture, repair_stand_in.gym
agent, hole = repair_stand_in.agent, repair_stand_in.hole


def test_a_control_that_no_person_has_settled_is_no_hole(
    gym: Path, agent: Agent, capsys: pytest.CaptureFixture[str]
) -> None:
    """Whoever wrote the gym, an agent perhaps, may be mistaken about it."""
    (gym / 'controls/must_fail').mkdir()
    (gym / 'controls/must_fail/own.diff').write_text(patch('2'))

    assert repaired(gym) == 2

    assert 'halves has nothing to repair: no answer that a person has' in capsys.readouterr().err
    assert not agent.ran()


def test_what_deepgym_check_had_against_the_gym_is_said_and_no_fault_of_the_repair(
    gym: Path, hole: str, agent: Agent, capsys: pytest.CaptureFixture[str]
) -> None:
    """An older DeepGym took a key that this one does not know."""
    metadata = json.loads((gym / 'metadata.json').read_text())
    (gym / 'metadata.json').write_text(json.dumps(metadata | {'description': 'It halves.'}))

    assert repaired(gym) == 0

    out = capsys.readouterr().out
    said = 'deepgym check refuses halves as it is, and a repair leaves that so: metadata.json: '
    assert f'\n{said}description: ' in out and out.count('description: ') == 1
    assert 'metadata' not in agent.saw().asked


def test_it_takes_the_name_of_a_registered_gym(
    gym: Path, hole: str, agent: Agent, capsys: pytest.CaptureFixture[str]
) -> None:
    """As ``deepgym qa`` and ``deepgym settle`` do."""
    _cli('register', str(gym))

    assert repaired(Path('local/halves')) == 0

    assert f', and your own is as it was: {gym}\n' in capsys.readouterr().out


def test_a_node_that_the_agent_does_not_get_is_said_first(
    gym: Path,
    hole: str,
    agent: Agent,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr('deepgym.factory.repair.check_node', lambda *cli: print('No Node.'))

    assert repaired(gym) == 0

    said, starts, _ = capsys.readouterr().out.partition('Claude Code repairs the verifier')
    assert starts and 'No Node.\n' in said


def test_a_new_fault_in_the_same_file_counts(gym: Path, hole: str, agent: Agent) -> None:
    metadata = json.loads((gym / 'metadata.json').read_text()) | {'description': 'It halves.'}
    (gym / 'metadata.json').write_text(json.dumps(metadata))
    agent.writes(
        {'verifier.py': verifier(), 'metadata.json': json.dumps(metadata | {'timeout': 'x'})}
    )

    assert repaired(gym) == 1

    assert 'metadata.json: timeout: ' in agent.saw().asked


@pytest.mark.parametrize(
    ('name', 'why'),
    [
        ('repo/head/x.py', 'halves holds repo/head, which Git could take for a part of a rep'),
        ('link', 'a repair needs a self-contained folder without symlinks, but '),
    ],
)
def test_a_gym_that_no_build_can_deliver_is_refused_at_once(
    name: str,
    why: str,
    gym: Path,
    hole: str,
    agent: Agent,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (gym / name).parent.mkdir(exist_ok=True)
    if name == 'link':
        (gym / name).symlink_to('task.md')
    else:
        (gym / name).write_text('x = 1\n')

    assert repaired(gym) == 2  # As ever where nothing was started.

    assert why in capsys.readouterr().err and not agent.ran()


def test_a_gym_that_takes_no_answers_says_so(
    agent: Agent, capsys: pytest.CaptureFixture[str]
) -> None:
    """Such as one that an agent plays, also if several of them share a file of their verifiers."""
    envs = Path(deepgym.__file__).parent / 'envs'
    played = next(path.parent for path in sorted(envs.rglob('reference_actions.json')))

    assert repaired(played) == 2

    assert 'takes no answers from a folder' in capsys.readouterr().err and not agent.ran()


def test_the_tests_of_a_harbor_task_are_left_to_a_person(
    tmp_path: Path,
    agent: Agent,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv('PATH', str(tmp_path))  # Without a CLI, which would not help either.
    task = task_folder(tmp_path / 'sums', '[environment]\ndocker_image = "fixture"\n')
    (task / 'solution').mkdir()
    (task / 'solution/solve.sh').write_text('true\n')

    assert repaired(task) == 2

    assert 'sums is a Harbor task: it has no ver' in capsys.readouterr().err and not agent.ran()


def test_where_no_repair_can_pass_none_begins(
    gym: Path,
    hole: str,
    agent: Agent,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr('deepgym.factory.repair.check_ready', lambda *_: 'It decides nothing.')

    assert repaired(gym) == 2

    assert 'Error: It decides nothing. So repair it with --mode docker' in capsys.readouterr().err
    assert not agent.ran()


@pytest.mark.parametrize(
    ('word', 'reference', 'why'),
    [
        ('', 'n // 2', 'These answers still wait for you to settle them: mine/two.diff'),
        ('open', 'n // 2', 'halves has nothing to repair: no answer that a person has settled'),
        ('wrong', 'n', 'QA of halves does not get as far as its answers here. reference_passes: '),
    ],
    ids=['nobody has settled it', 'the task leaves it open', 'the fix itself is refused'],
)
def test_nothing_starts_without_a_hole(
    word: str,
    reference: str,
    why: str,
    gym: Path,
    tmp_path: Path,
    agent: Agent,
    capsys: pytest.CaptureFixture[str],
) -> None:
    answered(gym, tmp_path / 'mine', two=patch('2'), two_py=INPUT)
    if word:
        settled(gym, 'two', word=word)
    (gym / 'reference_solution.diff').write_text(patch(reference))

    assert repaired(gym) == 2

    assert f'Error: {why}' in capsys.readouterr().err
    assert not agent.ran() and not [*(tmp_path / 'work').iterdir()]


@pytest.mark.parametrize(
    ('arguments', 'why'),
    [
        ([], 'Give a source, or a gym with --repair'),
        (['.', '--repair', '.'], '--repair takes the folder of a gym, and no source'),
        (['--repair', '.', '--request', 'x'], '--repair takes the folder of a gym, and no source'),
        (['--repair', 'halves'], 'halves is no folder'),
    ],
)
def test_it_takes_a_source_or_a_gym(
    arguments: list[str], why: str, agent: Agent, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _cli('build', *arguments, '--agent', 'claude') == 2
    assert why in capsys.readouterr().err
