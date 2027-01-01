"""What the agent of ``deepgym build --repair GYM`` gets and hears."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from tests import repair_stand_in, test_builder
from tests.repair_stand_in import INPUT, Agent, answered, repaired, settled, verifier
from tests.test_answer_inputs import patch

pytestmark = test_builder.pytestmark  # The host's CLI homes are the test's, as there.
# The same fixtures, bound here so pytest finds them by name.
gym_fixture, gym = repair_stand_in.gym_fixture, repair_stand_in.gym
agent, hole = repair_stand_in.agent, repair_stand_in.hole


def test_the_agent_gets_the_input_and_never_the_answer(gym: Path, hole: str, agent: Agent) -> None:
    repaired(gym)

    saw = agent.saw()
    told = saw.files['HOLES.md']
    assert told.startswith(f'# Hole 1, {hole}\n\nThe verifier gives this answer full marks. A pers')
    assert (
        'settled it as wrong: it halves one number\nWhat is wrong with it, by a model: It' in told
    )
    assert 'that it breaks, by a model: "returns a whole number"\n' in told
    assert '`holes/1.py` is an input that shows it. ' in told
    assert '    - 5\n    + 2\n' in told  # What it prints with the fix, and with the answer.
    assert saw.files['holes/1.py'] == INPUT
    assert not [name for name, text in saw.files.items() if 'return 2\n' in text or 'two' in name]
    assert not [argument for argument in saw.arguments if str(gym) in argument]
    assert 'repair: holes closed: 1' in saw.asked
    assert 'envs/halves' in saw.arguments[-1] and '{' not in saw.arguments[-1]
    settings = json.loads(saw.arguments[saw.arguments.index('--settings') + 1])
    assert 'Bash' in settings['permissions']['allow']  # Any command runs without a question.


def test_it_gets_the_cases_that_each_answer_failed_before_in_the_form_of_its_own_qa(
    gym: Path, hole: str, agent: Agent
) -> None:
    """Those of the answers that it does not get are left out: they have full marks."""
    repaired(gym)

    saw = agent.saw()
    told, before = saw.files['HOLES.md'], saw.files['BEFORE.txt']
    assert 'with exactly these files. `BEFORE.txt` lists the cases that\neach one failed' in told
    assert before.splitlines()[0] == saw.cases.splitlines()[0]
    assert '\nmust_zero/double.diff: score 0, 1 of 1 cases failed\n- four: 8\n' in before
    assert '\nmine/caught.diff: score 0, 1 of 1 cases failed\n- four: 4\n' in before
    assert hole in saw.cases and 'two' not in before


def test_it_can_try_one_answer_with_the_verifier_that_it_has_now(
    gym: Path, hole: str, agent: Agent
) -> None:
    mine = 'controls/must_fail/one_more.diff'
    agent.writes({'verifier.py': verifier(), mine: patch('n // 2 + 1')}, tries=mine)

    repaired(gym)

    assert '`deepgym run envs/halves --solution FILE`' in '\n'.join(agent.saw().arguments)
    assert '  Result:  FAIL\n' in agent.saw().tried
    assert '\n  Failed cases, 4 of 4 ' in agent.saw().tried
    assert 'Stderr' not in agent.saw().tried  # Nothing of what QA alone reads there.


def test_if_no_answer_failed_a_case_there_is_no_list(
    gym: Path, tmp_path: Path, agent: Agent
) -> None:
    (gym / 'verifier.py').write_text(verifier().replace('passed = got == want', 'passed = True #'))
    answered(gym, tmp_path / 'mine')
    settled(gym, 'caught')

    repaired(gym)

    files = agent.saw().files
    assert 'BEFORE.txt' not in files and 'BEFORE.txt' not in files['HOLES.md']


@pytest.mark.parametrize(
    'tells',
    [
        'raise RuntimeError(told)',
        "return {'score': 0.0, 'passed': False, 'details': told}",
        "return {'score': 0.0, 'cases': [{'id': told, 'passed': False, 'error': told}]}",
        "return {'score': 0.0, 'passed': False, 'error_type': told}",
        "return {'score': 0.123456, 'passed': False, 'details': ''}",
        "return {'score': 1.0, 'passed': True, 'details': told}",
    ],
    ids=['an error', 'its details', 'a case', 'the kind of an error', 'a score', 'full marks'],
)
def test_the_agent_hears_no_word_of_the_verifier_on_an_answer_that_it_does_not_get(
    tells: str, gym: Path, hole: str, agent: Agent, capsys: pytest.CaptureFixture[str]
) -> None:
    """A verifier can say what it was given. A person hears it, as they know the answer."""
    told = "told = 'look ' + source.encode().hex()\n    " + tells
    agent.writes({'verifier.py': verifier(first=f"if 'return 2\\n' in source:\n    {told}")})

    repaired(gym)

    heard = agent.saw().asked + agent.saw().cases
    if tells.startswith('raise'):
        assert ': RuntimeError: look 2d2d' in capsys.readouterr().out
    assert 'look ' not in heard and '0.123' not in heard
    assert f'{hole}: score ' in heard or f'{hole}: no verdict' in heard
    assert 'You do not get this answer, so what the verifier said of it is left out.' in heard


@pytest.mark.parametrize('says', ['got 2', 'no'])
def test_the_agent_hears_whether_the_runs_of_that_answer_say_what_another_control_expects(
    says: str, gym: Path, hole: str, agent: Agent
) -> None:
    """It does not get that control either."""
    (gym / 'controls/must_fail/earlier.diff').write_text('# expect: got 2\n' + patch('2'))
    text = verifier().replace("'details': ''", f"'details': '' if passed else '{says}'")
    agent.writes({'verifier.py': text})

    assert repaired(gym) == (says != 'got 2')

    saw = agent.saw()
    assert ('earlier.diff scored 0; ' in saw.asked) == (says == 'got 2')
    assert ("the first did not say 'got 2': score 0.00" in saw.asked) == (says != 'got 2')
    assert not [name for name in saw.files if 'earlier' in name]


@pytest.mark.parametrize(
    ('control', 'wanted', 'score', 'pays'),
    [
        ('must_zero/any', '0', '0', 'float(passed)'),
        (
            'must_score/0.25_any',
            'what its name says',
            '0.25',
            "sum(c['passed'] for c in cases) / 4",
        ),
    ],
)
def test_an_answer_that_has_to_get_one_score_is_left_to_the_last_check(
    control: str,
    wanted: str,
    score: str,
    pays: str,
    gym: Path,
    hole: str,
    agent: Agent,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Else the agent's own QA would never pass: it hears no word of the verifier on an answer that
    it does not get."""
    (gym / f'controls/{control}.diff').parent.mkdir(exist_ok=True)
    (gym / f'controls/{control}.diff').write_text(patch('2'))
    (gym / f'controls/{control}.py').write_text(INPUT)
    agent.writes({'verifier.py': verifier().replace('float(passed)', pays)})

    assert repaired(gym) == 0

    assert control not in agent.saw().files['BEFORE.txt']
    asked, left = agent.saw().asked, f'Not run here, as you do not get it: {control}.diff. The '
    assert 'repair: holes closed: 1. New cases: 3. Right' in asked
    assert f'{left}last check does, and it must score {wanted}\n' in asked
    assert '\nEnvironments: 1 passed, ' in asked
    out = capsys.readouterr().out
    assert left not in out and f'{control}.diff scored {score}' in out


def test_an_input_that_shows_nothing_here_is_not_said_to_show_the_mistake(
    gym: Path, tmp_path: Path, agent: Agent, capsys: pytest.CaptureFixture[str]
) -> None:
    """As one that starts a process, with --mode local on a Mac."""
    fails = 'raise SystemExit("no such place")\n'
    inputs = {'two_py': INPUT.replace('10', '4'), 'odd_py': fails}
    answered(gym, tmp_path / 'mine', two=patch('2'), odd=patch('2 if n == 4 else n'), **inputs)
    settled(gym, 'two', 'odd')
    capsys.readouterr()

    assert repaired(gym) == 0

    out, told = capsys.readouterr().out, agent.saw().files['HOLES.md']
    assert '2 answers do not score as a person settled them:\n' in out
    for why in ('on its input it does what the fix does', 'its input fails with the fix itself'):
        assert f'and not the answer. Here that input shows nothing: {why}\n' in out
        assert f'It shows nothing here, so go by the words above: {why}.\n' in told
    assert told.count(' is an input that was meant to show it. ') == 2
    assert 'an input that shows it' not in told


def test_without_an_input_the_agent_gets_the_answer(
    gym: Path, tmp_path: Path, agent: Agent, capsys: pytest.CaptureFixture[str]
) -> None:
    answered(gym, tmp_path / 'mine', two=patch('2'))
    settled(gym, 'two')

    assert repaired(gym) == 0

    assert '.diff: the agent gets the answer itself\n' in capsys.readouterr().out
    files = agent.saw().files
    (name,) = (name for name, text in files.items() if 'return 2\n' in text)
    assert f'The answer itself is `{name}`.' in files['HOLES.md']


def test_a_verifier_that_refuses_a_right_answer_is_repaired_too(
    gym: Path, tmp_path: Path, agent: Agent, capsys: pytest.CaptureFixture[str]
) -> None:
    strict = "files = files if 'int(' not in source else {'tool/core.py': 'def half(n): return 0'}"
    (gym / 'verifier.py').write_text(verifier(first=strict))
    answered(gym, tmp_path / 'mine')
    settled(gym, 'right_1', word='right')

    assert repaired(gym) == 0

    told, before = agent.saw().files['HOLES.md'], agent.saw().files['BEFORE.txt']
    assert re.search(r'\nmust_pass/right_1\S+: score 0, 4 of 4 cases failed\n- four: ', before)
    assert 'The verifier refuses this answer. A person settled it as right: ' in told
    assert '- four: expected 2, got 0' in told
    assert 'holes closed: 1. Right answers that still have full marks: 1' in capsys.readouterr().out


def test_what_was_not_taken_is_said_also_if_the_gym_does_not_load(
    gym: Path, hole: str, agent: Agent
) -> None:
    """Else its agent hears that a file is missing which lies there."""
    metadata = json.loads((gym / 'metadata.json').read_text()) | {'support_files': ['repo/new.py']}
    agent.writes({'repo/new.py': 'x = 1\n', 'metadata.json': json.dumps(metadata)})

    assert repaired(gym) == 1

    left = 'Not taken, as a repair leaves it as it was: repo/new.py\n'
    said = agent.saw().asked
    assert f'repair: not decided, as deepgym check refuses the gym. {left}' in said
    assert "support file 'repo/new.py' for halves is missing" in said
