"""The last check of ``deepgym build --repair GYM``, after one of its agent that shows the same."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from deepgym.core import DeepGym
from deepgym.factory.builder_checks import Checks
from deepgym.factory.repair_gate import gate_repair, look
from deepgym.qa import QAReport, run_qa
from tests import repair_stand_in, test_builder
from tests.build_records import a_report
from tests.repair_stand_in import Agent, answered, repaired, settled
from tests.test_answer_inputs import patch

pytestmark = test_builder.pytestmark  # The host's CLI homes are the test's, as there.
# The same fixtures, bound here so pytest finds them by name.
gym_fixture, gym = repair_stand_in.gym_fixture, repair_stand_in.gym
agent, hole = repair_stand_in.agent, repair_stand_in.hole


@pytest.fixture
def ran(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """The gyms that QA ran on, of which the first is the person's. It runs on this machine, and
    the build takes it for another one."""
    ran = []

    def runs(gym: Path, *asked: object) -> QAReport:
        ran.append(gym)
        return run_qa(gym, *asked)

    monkeypatch.setattr('deepgym.factory.repair_gate.run_qa', runs)
    monkeypatch.setattr('deepgym.factory.repair.Checks', lambda mode: Checks('e2b'))
    return ran


def test_a_repair_that_has_passed_is_not_checked_again(
    gym: Path, tmp_path: Path, agent: Agent, ran: list[Path], capsys: pytest.CaptureFixture[str]
) -> None:
    answered(gym, tmp_path / 'mine', two=patch('2'))
    settled(gym, 'two')

    assert repaired(gym) == 0

    assert len(ran) == 2
    out = capsys.readouterr().out
    assert '\nDeepGym checked exactly these files at ' in out and 'holes closed: 1' in out


def test_one_with_an_answer_that_its_agent_does_not_get_is(
    gym: Path, hole: str, agent: Agent, ran: list[Path], capsys: pytest.CaptureFixture[str]
) -> None:
    assert repaired(gym) == 0

    assert len(ran) == 3
    assert '\nDeepGym checks it now, with --mode e2b. ' in capsys.readouterr().out


def test_it_hangs_on_the_gym_on_what_was_not_taken_and_on_the_answers(
    gym: Path, tmp_path: Path
) -> None:
    mine, elsewhere = tmp_path / 'mine', tmp_path / 'elsewhere.diff'
    answered(gym, mine, two=patch('2'))
    settled(gym, 'two')
    elsewhere.write_text(patch('n'))
    (mine / 'linked.diff').symlink_to(elsewhere)
    client = DeepGym(mode='local')
    before = look(gym, [mine], client)
    known = []

    def is_known(**writes: str) -> bool:
        """Whether a repair that *writes* these files into the gym was asked for before."""
        made = Path(shutil.copytree(gym, tmp_path / str(len(known)) / gym.name))
        for name, text in writes.items():
            (made / name).with_suffix('.py' if name == 'verifier' else '.md').write_text(text)
        gate_repair(before, made, client, runs=lambda *asked: known.append(asked[0]) or _PASSED)
        return known[-1] in known[:-1]

    assert [is_known(), is_known()] == [False, True]
    assert [is_known(verifier='# Another.'), is_known(task='Another.')] == [False, False]
    (mine / 'caught.diff').write_text(patch('n + 1'))
    assert [is_known(), is_known()] == [False, True]
    elsewhere.write_text(patch('n + 2'))
    assert [is_known(), is_known()] == [False, True]


_PASSED = a_report('pass')
