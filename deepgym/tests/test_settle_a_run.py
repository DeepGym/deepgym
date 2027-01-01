"""``deepgym settle ENV RUN``: a person settles what a model answered, by the number of its run."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pytest

from deepgym.core import DeepGym
from deepgym.models import Action
from deepgym.qa.control_files import read_controls
from deepgym.qa.gate import QAOptions, run_qa
from deepgym.registry import load_environment_dir
from deepgym.traces import Trace, traces_dir, write_trace
from tests.single_turn_support import single_turn
from tests.test_factory import _cli
from tests.test_qa_answers import _FIVE, _REPAIRED, _SWAPPED, _ZERO, _answers
from tests.test_qa_answers import gym as gym_fixture  # noqa: F401

_WORD = ('--by', 'Ada', '--why', 'the task allows it')
_KEY = 'ghp_' + 'A1b2C3d4' * 5
_RIGHT = 'deepgym qa fails as long as the verifier gives such an answer less than full marks.\n'
_WRONG = 'deepgym qa fails as long as the verifier gives such an answer full marks.\n'
_CLEARER = (
    'Or make the task clear where it can be read in two ways, as long as nobody has trained on the '
    'gym, and settle the answer again.\n'
)


@pytest.fixture
def gym(gym_fixture: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:  # noqa: F811
    """A gym whose verifier pays ``return 5``, and refuses ``return b + a``."""
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'reports'))
    monkeypatch.setenv('DEEPGYM_TRACES_DIR', str(tmp_path / 'traces'))
    which = shutil.which
    there = lambda name: None if name == 'claude' else which(name)  # noqa: E731
    monkeypatch.setattr('deepgym.cli_settle.shutil.which', there)
    return gym_fixture


def _ran(gym: Path, answer: str, dg: DeepGym, **changed: object) -> Trace:
    """A model's run at *gym* that gave *answer*, whose trace is there with what has *changed*."""
    trace, _ = single_turn(dg, load_environment_dir(gym), answer)
    trace = trace.model_copy(update=changed)
    write_trace(trace)
    return trace


def _settle(gym: Path, *runs: str, word: str = 'right') -> int:
    return _cli('settle', str(gym), *runs, '--as', word, *_WORD)


@pytest.mark.parametrize(
    ('answer', 'word', 'kind', 'says'),
    [
        (
            _SWAPPED,
            'right',
            'must_pass',
            f'{_RIGHT}The verifier did so in run {{run}}, and the gym has not changed since. So '
            f'repair the test that refuses a right answer, then: deepgym qa {{gym}}\n{_CLEARER}',
        ),
        (
            _FIVE,
            'wrong',
            'must_fail',
            f'{_WRONG}The verifier did so in run {{run}}, and the gym has not changed since. So '
            'add a test for the mistake that gets through, then: deepgym qa {gym}\n',
        ),
        (_FIVE, 'right', 'must_pass', f'{_RIGHT}Next: deepgym qa {{gym}}\n'),
        (_ZERO, 'wrong', 'must_fail', f'{_WRONG}Next: deepgym qa {{gym}}\n'),
    ],
)
def test_the_answer_of_a_run_is_a_control_from_then_on(
    gym: Path,
    local_dg: DeepGym,
    capsys: pytest.CaptureFixture[str],
    answer: str,
    word: str,
    kind: str,
    says: str,
) -> None:
    trace = _ran(gym, answer, local_dg)
    run = trace.trace_id[:8]

    assert _settle(gym, run, word=word) == 0

    (control,) = (gym / 'controls').rglob('*.py')
    assert control.parent.name == kind and re.fullmatch(
        rf'run_{run}-[0-9a-f]{{8}}\.py', control.name
    )
    line, _, text = control.read_text().partition('\n')
    assert re.fullmatch(
        r'# settled by Ada on [-\d]{10} \(task [0-9a-f]{8}, written by m in run '
        rf'{trace.trace_id} with --mode local\): the task allows it',
        line,
    )
    assert text == answer
    settled = f'run_{run}.py is settled as {word}: {control}\n'
    assert capsys.readouterr().out == settled + says.format(run=run, gym=gym)
    # What QA gives it is what the run got, so the word is what decides.
    (graded,) = (c.graded for c in _report(gym, local_dg).checks if c.name == 'controls')
    assert graded[f'{kind}/{control.name}'].score == trace.result.score


def _report(gym: Path, dg: DeepGym):  # noqa: ANN202
    return run_qa(gym, dg, QAOptions(reruns=0))


def test_whoever_settles_it_repairs_the_verifier_and_qa_agrees(
    gym: Path, local_dg: DeepGym
) -> None:
    _settle(gym, _ran(gym, _SWAPPED, local_dg).trace_id)
    _settle(gym, _ran(gym, _FIVE, local_dg).trace_id, word='wrong')
    assert _controls(gym, local_dg) == 'fail'

    (gym / 'verifier.py').write_text(_REPAIRED)

    assert _controls(gym, local_dg) == 'pass'


def _controls(gym: Path, dg: DeepGym) -> str:
    (status,) = (c.status for c in _report(gym, dg).checks if c.name == 'controls')
    return status


@pytest.mark.parametrize(
    ('file', 'text', 'says'),
    [
        (
            'verifier.py',
            _REPAIRED,
            'The gym has changed since run {run}, so its score says nothing',
        ),
        ('task.md', 'Write `add`.\n', 'The task has changed since run {run}: your word counts for'),
        ('metadata.json', '{"name": "sums", "difficulty": "hard"}', ''),
    ],
)
def test_it_says_what_has_changed_since_the_run(
    gym: Path,
    local_dg: DeepGym,
    capsys: pytest.CaptureFixture[str],
    file: str,
    text: str,
    says: str,
) -> None:
    run = _ran(gym, _SWAPPED, local_dg).trace_id[:8]
    (gym / file).write_text(text)

    assert _settle(gym, run) == 0

    _, second, *rest = capsys.readouterr().out.splitlines()
    assert second.startswith(says.format(run=run) or _RIGHT.strip())
    if says:  # Nobody knows what it gets now.
        assert rest[1:3] == [
            f'Next: deepgym qa {gym}',
            'If that fails, repair the test that refuses a right answer, and run QA again.',
        ]


def test_a_grading_that_broke_down_says_nothing_of_the_verifier(
    gym: Path, local_dg: DeepGym, capsys: pytest.CaptureFixture[str]
) -> None:
    graded = _ran(gym, _SWAPPED, local_dg).result
    lost = graded.model_copy(update={'error_type': 'sandbox_failure'})

    assert _settle(gym, _ran(gym, _SWAPPED, local_dg, result=lost).trace_id) == 0

    assert f'\nNext: deepgym qa {gym}\nIf that fails, repair ' in capsys.readouterr().out


def test_a_copy_of_the_gym_under_another_name_is_the_same_gym(
    gym: Path, local_dg: DeepGym, capsys: pytest.CaptureFixture[str]
) -> None:
    run = _ran(gym, _SWAPPED, local_dg).trace_id[:8]
    moved = gym.rename(gym.with_name('totals'))

    assert _settle(moved, run) == 0

    assert (
        f'The verifier did so in run {run}, and the gym has not changed' in capsys.readouterr().out
    )


def test_it_names_the_file_of_a_secret_and_not_the_secret(
    gym: Path, local_dg: DeepGym, capsys: pytest.CaptureFixture[str]
) -> None:
    run = _ran(gym, f'KEY = {_KEY!r}\n{_ZERO}', local_dg).trace_id

    assert _settle(gym, run) == 0

    (control,) = (gym / 'controls').rglob('*.py')
    said = capsys.readouterr()
    assert f'Something in {control} looks like a secret, take it out before you hand' in said.out
    assert _KEY in control.read_text() and _KEY not in said.out + said.err


def test_an_answer_that_is_kept_already_keeps_its_name(
    gym: Path, tmp_path: Path, local_dg: DeepGym
) -> None:
    kept = '0123abcd'  # It could be the number of a run, but no run is meant.
    mine = _answers(tmp_path / 'a', **{kept: _SWAPPED})
    _cli('qa', str(gym), '--reruns', '0', '--answers', str(mine))

    assert _settle(gym, _ran(gym, _SWAPPED, local_dg).trace_id) == _settle(gym, kept) == 0

    (control,) = read_controls(gym)[0]
    assert control.name.startswith(f'{kept}-') and 'written by' not in control.settled
    assert json.loads((gym / 'metadata.json').read_text()) == {'name': 'sums'}


def test_two_runs_with_one_answer_have_one_control(
    gym: Path, local_dg: DeepGym, capsys: pytest.CaptureFixture[str]
) -> None:
    first, second = (_ran(gym, _SWAPPED, local_dg).trace_id[:8] for _ in range(2))

    assert _settle(gym, first, second) == _settle(gym, second) == 0

    (control,) = (gym / 'controls').rglob('*.py')
    said = capsys.readouterr().out
    assert said.count(f' is settled as right: {control}\n') == 3
    assert control.name.startswith(f'run_{first}-') and f'\nrun_{second}.py is settled as' in said


_NO_ANSWERS = (
    'sums has no answers to settle. deepgym qa takes some with --answers, and that of a model goes '
    'by the number of its run, or by the first 8 letters of it'
)


@pytest.mark.parametrize(
    ('name', 'says'),
    [
        ('{run:.7}', _NO_ANSWERS),
        ('{run:.31}g', _NO_ANSWERS),
        ('0' * 8, 'no run in {traces} has the number 00000000, nor one that begins so'),
        ('{run:.8}', '{run:.8} can be run {run} or {twin}'),
    ],
)
def test_a_number_has_to_be_that_of_one_run(
    gym: Path, local_dg: DeepGym, capsys: pytest.CaptureFixture[str], name: str, says: str
) -> None:
    run = _ran(gym, _SWAPPED, local_dg).trace_id
    twin = f'{run[:-1]}{"0" if run[-1] == "f" else "f"}'
    known = {'run': min(run, twin), 'twin': max(run, twin), 'traces': traces_dir()}
    (traces_dir() / f'{twin}.jsonl').write_text('{}\n')
    (traces_dir() / f'{run}.qa.jsonl').write_text('{}\n')  # That is no run.

    assert _settle(gym, name.format(**known)) == 2

    assert capsys.readouterr().err == f'Error: {says.format(**known)}. Nothing was settled\n'
    assert not (gym / 'controls').exists()


_CLI = Action(action_type='cli', content='codex exec')


@pytest.mark.parametrize(
    ('answer', 'action', 'why'),
    [
        (
            f'```python\n{_ZERO}```',
            _CLI,
            'was that of an agent inside the sandbox, which leaves no',
        ),
        ('return 1\r\n', None, 'has an answer with a carriage return in it, as Windows ends its'),
        (None, None, 'has no whole answer: the model gave none, or a limit cut it off'),
    ],
)
def test_a_run_without_an_answer_that_a_control_can_hold_is_refused(
    gym: Path,
    local_dg: DeepGym,
    capsys: pytest.CaptureFixture[str],
    answer: str | None,
    action: Action | None,
    why: str,
) -> None:
    trace, _ = single_turn(
        local_dg, load_environment_dir(gym), answer or _ZERO, *['output_limit'] * (not answer)
    )
    if action:
        (step,) = trace.steps
        trace = trace.model_copy(update={'steps': (step.model_copy(update={'action': action}),)})
    write_trace(trace)

    assert _settle(gym, trace.trace_id) == 2

    assert f'Error: run {trace.trace_id[:8]} {why}' in capsys.readouterr().err
    assert not (gym / 'controls').exists()


def test_the_run_at_another_gym_is_none_of_this_one(
    gym: Path, tmp_path: Path, local_dg: DeepGym, capsys: pytest.CaptureFixture[str]
) -> None:
    other = tmp_path / 'other'
    _cli('new', 'other', '--kind', 'function', '--dir', str(tmp_path))
    run = _ran(other, _ZERO, local_dg).trace_id[:8]
    (broken := traces_dir() / f'{"ab" * 16}.jsonl').write_text('{"event": "start"}\n')
    capsys.readouterr()

    assert _settle(gym, run) == _settle(gym, broken.stem) == 2

    first, second = capsys.readouterr().err.splitlines()
    assert first == f'Error: run {run} was at other, not at sums. Nothing was settled'
    assert second.startswith('Error: run abababab could not be read: ')
