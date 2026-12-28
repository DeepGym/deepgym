"""A sandbox that fails while a changed verifier is checked says nothing of the change."""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import pytest

from deepgym.core import DeepGym
from deepgym.models import BatchResult, Environment
from tests import repair_stand_in, test_builder
from tests.repair_stand_in import KEEP, NUMBERS, Agent, repaired, settled, verifier
from tests.test_factory import _cli
from tests.test_qa_no_verdict import _SAID, _judged

pytestmark = test_builder.pytestmark  # The host's CLI homes are the test's, as there.
# The same fixtures, bound here so pytest finds them by name.
gym_fixture, gym = repair_stand_in.gym_fixture, repair_stand_in.gym
agent, hole = repair_stand_in.agent, repair_stand_in.hole

_FIX, _RIGHT, _TWO, _CAUGHT, _DOUBLE = (
    f'return {line}\n' for line in ('n // 2', 'int(n // 2)', '2', 'n', 'n * 2')
)
_UNKNOWN = 'the sandbox failed on these answers, so nobody knows yet what the repair does to them: '


@contextmanager
def _losing(*lines: str, error: str = 'sandbox_error', new: bool = True) -> Iterator[None]:
    """Let the sandbox fail with that *error* wherever the *new* verifier, or the one from before,
    grades an answer with one of these *lines*."""
    grade = DeepGym.run_batch

    def run_batch(
        self: DeepGym, env: Environment, outputs: Sequence[str], **options: object
    ) -> BatchResult:
        batch = grade(self, env, outputs, **options)
        if ('below zero' in env.verifier_source) != new:
            return batch
        runs = [
            _judged(0, error) if any(line in answer for line in lines) else run
            for answer, run in zip(outputs, batch.results, strict=True)
        ]
        return batch.model_copy(update={'results': runs})

    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(DeepGym, 'run_batch', run_batch)
        yield


@pytest.mark.parametrize(
    ('lines', 'error', 'named'),
    [
        ([_RIGHT], 'unknown_error', 'mine/right_1.diff'),
        ([_TWO], 'policy_sandbox_failure', '{hole}'),
        ([_FIX, _CAUGHT], 'sandbox_error', 'reference, mine/caught.diff'),
    ],
    ids=['on a right answer', 'on the hole', 'on the fix and a wrong answer'],
)
def test_nobody_knows_yet_whether_the_repair_is_good(
    lines: list[str],
    error: str,
    named: str,
    gym: Path,
    hole: str,
    agent: Agent,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with _losing(*lines, error=error):
        assert repaired(gym) == 2
        out = capsys.readouterr().out
        unknown = f' repair: {_UNKNOWN}{named.format(hole=hole)}'
        assert f'\nGate inconclusive: halves.{unknown}. Your gym is as it was: ' in out
        assert f'\nhalves:{unknown}\n' in agent.saw().asked  # So the agent mends nothing either.
        new = re.search(r'^Gym: (.*)$', out, re.M)[1]
        assert out.splitlines()[-1].startswith(f'Next: deepgym qa {new} ')

        assert _cli('qa', new, '--reruns', '0') == 2
        assert ': repair: ' not in capsys.readouterr().out

    assert _cli('qa', new, '--reruns', '0') == 0
    said = capsys.readouterr().out
    assert f'\nWrong answers that had full marks and have less now: {hole}\n' in said
    assert '\nRight answers that still have full marks: 2\n' in said


def test_the_harm_that_shows_counts_all_the_same(
    gym: Path, hole: str, agent: Agent, capsys: pytest.CaptureFixture[str]
) -> None:
    agent.writes({'verifier.py': verifier(NUMBERS.replace('four', '4'))})
    with _losing(_RIGHT):
        assert repaired(gym) == 1

    harm = f'cases that are gone: four. {KEEP}; {_UNKNOWN}mine/right_1.diff\n'
    assert harm in capsys.readouterr().out


def test_a_verifier_that_pays_for_a_broken_sandbox_does_harm(
    gym: Path, hole: str, agent: Agent, capsys: pytest.CaptureFixture[str]
) -> None:
    paid = {'score': 1.0, 'passed': True, 'details': '', 'error_type': 'policy_sandbox_failure'}
    pays = f'if {_CAUGHT!r} in source:\n    return {paid}'
    agent.writes({'verifier.py': verifier(first=pays)})

    assert repaired(gym) == 1

    assert 'wrong answers that get full marks now: mine/caught.diff\n' in capsys.readouterr().out


@pytest.mark.parametrize('error', ['timeout', 'invalid_score'])
def test_a_verifier_that_gives_no_verdict_itself_does_harm_as_before(
    error: str, gym: Path, hole: str, agent: Agent, capsys: pytest.CaptureFixture[str]
) -> None:
    with _losing(_RIGHT, error=error):
        assert repaired(gym) == 1

    harm = 'right answers that lost their full marks: mine/right_1.diff\n'
    assert harm in capsys.readouterr().out


def test_a_hole_that_does_not_show_for_that_is_not_called_none(
    gym: Path, hole: str, agent: Agent, capsys: pytest.CaptureFixture[str]
) -> None:
    with _losing(_TWO, new=False):
        assert repaired(gym) == 2

    why = f'Error: The sandbox failed on {hole} ({_SAID}), so nobody knows whether halves has '
    assert f'{why}something to repair. Run the command again\n' in capsys.readouterr().err
    assert not agent.ran()


def test_nor_is_there_one_if_another_control_was_lost(
    gym: Path, hole: str, agent: Agent, capsys: pytest.CaptureFixture[str]
) -> None:
    (gym / 'verifier.py').write_text(verifier())
    with _losing(_DOUBLE):
        assert repaired(gym) == 2

    assert 'Error: halves has nothing to repair: ' in capsys.readouterr().err


def test_a_hole_is_repaired_though_the_sandbox_fails_on_another_answer(
    gym: Path, hole: str, agent: Agent
) -> None:
    settled(gym, 'caught')
    with _losing(_CAUGHT, new=False):
        assert repaired(gym) == 0


@pytest.mark.parametrize('line', [_RIGHT, _TWO], ids=['a right answer', 'a settled one'])
def test_of_a_change_by_hand_qa_says_nothing_either(
    line: str, gym: Path, hole: str, capsys: pytest.CaptureFixture[str]
) -> None:
    (gym / 'verifier.py').write_text(verifier())
    with _losing(line, error='sandbox_full'):
        assert _cli('qa', str(gym), '--reruns', '0') == 2
    out = capsys.readouterr().out
    assert ': repair: ' not in out  # As that would ask a person to settle the answer again.
    assert 'lost their full marks' not in out and 'not judged any more' not in out

    assert _cli('qa', str(gym), '--reruns', '0') == 0
    out = capsys.readouterr().out
    assert f'\nWrong answers that had full marks and have less now: {hole}\n' in out
    assert '\nRight answers that still have full marks: 2\n' in out
