"""``deepgym build --repair GYM``: a repaired verifier tries all that the old one tried."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import pytest

from deepgym.core import DeepGym
from deepgym.factory.approval import APPROVAL_FILE
from deepgym.factory.repair_gate import look
from tests import repair_stand_in, test_builder
from tests.repair_stand_in import KEEP, NUMBERS, Agent, repaired, verifier
from tests.test_factory import _cli

pytestmark = test_builder.pytestmark  # The host's CLI homes are the test's, as there.
# The same fixtures, bound here so pytest finds them by name.
gym_fixture, gym = repair_stand_in.gym_fixture, repair_stand_in.gym
agent, hole = repair_stand_in.agent, repair_stand_in.hole
_LOST = 'inputs that are gone from the numbered cases, or have another text there now: '


def _numbered(numbers: str) -> str:
    """A verifier with those *numbers* that has no names for its cases, as in the templates."""
    case = "{'id': f'case_{len(cases)}', 'input_summary': repr(n),"
    return verifier(numbers).replace("{'id': name,", case)


@pytest.mark.parametrize(
    ('numbers', 'said'),
    [
        ("[('', 10, 5), ('', 4, 2), ('', 5, 2)]", 'holes closed: 1. New cases: 1'),
        ("[('', 10, 5), ('', 7, 3), ('', 5, 2)]", f'{_LOST}1, such as 4. {KEEP}\n'),
        ("[('', 10, 5)]", f'{_LOST}2, such as 4. {KEEP}\n'),  # And not a word on case_1.
    ],
    ids=['beside them', 'in the place of one', 'in the place of both'],
)
def test_a_new_case_with_the_number_of_an_old_one_does_not_hide_that_it_is_gone(
    numbers: str,
    said: str,
    gym: Path,
    hole: str,
    agent: Agent,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (gym / 'verifier.py').write_text(_numbered("[('', 4, 2), ('', 5, 2)]"))
    agent.writes({'verifier.py': _numbered(numbers)})

    assert repaired(gym) == said.startswith(_LOST)

    assert f'halves: repair: {said}' in capsys.readouterr().out


@pytest.mark.parametrize(
    ('text', 'drawn'),
    [('repr(n)', False), ('f\'{n} {__import__("random").random()}\'', True)],
    ids=['alike in each run', 'otherwise in each run'],
)
def test_inputs_that_are_drawn_without_a_seed_are_none_to_keep(
    text: str, drawn: bool, gym: Path, hole: str
) -> None:
    """Else no repair of such a gym could count, whatever its agent does."""
    numbered = _numbered("[('', 4, 2)]").replace('repr(n),', f'{text},', 1)
    (gym / 'verifier.py').write_text(numbered)

    assert look(gym, (), DeepGym(mode='local')).marks.unsteady is drawn


def test_person_and_agent_hear_that_inputs_cannot_be_compared(
    gym: Path, hole: str, agent: Agent, capsys: pytest.CaptureFixture[str]
) -> None:
    """Here a text holds what the answer gave, so a wrong one names other inputs. 4 is lost."""

    def named(numbers: str) -> str:
        return _numbered(numbers).replace('repr(n),', "f'{n} gives {got}',", 1)

    (gym / 'verifier.py').write_text(named("[('', 4, 2)]"))
    agent.writes({'verifier.py': named("[('', 10, 5), ('', 7, 3)]")})

    repaired(gym)

    said = 'full marks: 2. The numbered cases name other inputs from run to run, so nobody can say '
    assert said in capsys.readouterr().out
    assert said in agent.saw().asked


def test_qa_of_the_copy_names_a_lost_case_also_where_no_answers_are_kept(
    gym: Path,
    hole: str,
    tmp_path: Path,
    agent: Agent,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """As for somebody who got the gym with its controls alone."""
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'reports of another machine'))
    agent.writes({'verifier.py': verifier(NUMBERS.replace('four', '4'))})
    assert repaired(gym) == 1
    copy = re.search(r'^Gym: (.*)$', capsys.readouterr().out, re.M)[1]

    for _ in range(2):  # Nor is it forgotten once it is said.
        assert _cli('qa', copy, '--mutants', '--approve', '--by', 'Ada') == 1
        out = capsys.readouterr().out
        assert f'halves: repair: cases that are gone: four. {KEEP}\n' in out
        assert '\nCases that are gone: four\n' in out
    assert not (Path(copy) / APPROVAL_FILE).exists()

    (Path(copy) / 'verifier.py').write_text(verifier())
    for said in (True, False):  # Once it is back, there is nothing more to say.
        assert _cli('qa', copy, '--reruns', '0') == 0
        out = capsys.readouterr().out
        assert 'halves: repair: ' not in out and ('\nSince ' in out) is said


def test_a_person_can_drop_a_case_in_their_own_gym(
    gym: Path, hole: str, agent: Agent, capsys: pytest.CaptureFixture[str]
) -> None:
    """As one that asked for what the task never said: they take the copy all the same."""
    agent.writes({'verifier.py': verifier(NUMBERS.replace('four', '4'))})
    assert repaired(gym) == 1
    copy = re.search(r'^Gym: (.*)$', capsys.readouterr().out, re.M)[1]

    shutil.copytree(copy, gym, dirs_exist_ok=True)

    assert _cli('qa', str(gym), '--mutants', '--approve', '--by', 'Ada') == 0
    out = capsys.readouterr().out
    assert '\nCases that are gone: four\n' in out and 'halves: repair: ' not in out


def test_a_verifier_that_breaks_has_lost_no_input(
    gym: Path, hole: str, agent: Agent, capsys: pytest.CaptureFixture[str]
) -> None:
    (gym / 'verifier.py').write_text(_numbered("[('', 4, 2)]"))
    agent.writes({'verifier.py': _numbered("[('', 4, 2), ('', 'seven', 3)]")})

    assert repaired(gym) == 1

    out = capsys.readouterr().out
    assert 'halves: reference_passes: score 0.00 (The verifier crashed' in out
    assert _LOST not in out  # Each is there, and nothing is to be put back.


def test_a_case_with_a_name_may_word_its_input_otherwise(
    gym: Path, hole: str, agent: Agent
) -> None:
    def said(numbers: str, words: str) -> str:
        return verifier(numbers).replace("'id': name,", f"'id': name, 'input_summary': {words},")

    (gym / 'verifier.py').write_text(said("[('four', 4, 2)]", 'repr(n)'))
    agent.writes({'verifier.py': said(NUMBERS, "f'n is {n}'")})

    assert repaired(gym) == 0
