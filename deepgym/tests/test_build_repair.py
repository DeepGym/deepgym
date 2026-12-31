"""``deepgym build --repair GYM``: an agent repairs a verifier in a copy, if it does no harm."""

from __future__ import annotations

import json
import re
import shlex
import subprocess
from pathlib import Path

import pytest

from deepgym.factory.approval import APPROVAL_FILE, approval_check, content_hashes
from deepgym.factory.build_store import load_builds
from deepgym.factory.builder_gate import GateNotRunError
from deepgym.qa import QAReport, run_qa
from tests import repair_stand_in, test_builder
from tests.repair_stand_in import INPUT, KEEP, NUMBERS, Agent, answered, repaired, settled, verifier
from tests.test_answer_inputs import patch
from tests.test_factory import _cli

pytestmark = test_builder.pytestmark  # The host's CLI homes are the test's, as there.
# The same fixtures, bound here so pytest finds them by name.
gym_fixture, gym = repair_stand_in.gym_fixture, repair_stand_in.gym
agent, hole = repair_stand_in.agent, repair_stand_in.hole
_NEW = re.compile(r'^Gym: (.*)$', re.M)
_BROKEN = (
    'Wrong answers that are not judged any more, as the verifier breaks on them or they do not end'
)


def test_a_repair_closes_the_hole_in_a_copy(
    gym: Path, hole: str, agent: Agent, builds_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    own, old = patch('2 if n > 0 else n // 2'), 'controls/must_fail/old.diff'
    (gym / old).write_text(f'# expect: 1 of 1 wrong\n{patch("n")}')
    text = verifier().replace("'details': ''", "'details': '' if passed else '2 of 4 wrong'")
    made = {'verifier.py': text, 'controls/must_fail/one.diff': own}
    made[old] = f'# expect: of 4\n{patch("n")}'
    agent.writes({**made, 'task.md': 'x', f'controls/{hole}': patch('n * 3')})
    before = content_hashes(gym)

    assert repaired(gym) == 0

    out = capsys.readouterr().out
    gets = 'the agent gets its input, and not the answer\n'
    assert f'1 answer does not score as a person settled it:\n- {hole}: {gets}' in out
    first, start, _ = out.partition('\nClaude Code repairs the verifier in a copy of the gym now, ')
    assert start and 'Its model provider gets the gym for this, with its verifier.\n' in first
    assert 'The agent said last:\n\n> I added some numbers.\n\nGate passed: halves, ' in out
    new = Path(_NEW.search(out)[1])
    closed = 'holes closed: 1. New cases: 3. Right answers that still have full marks: 2'
    said = "must_fail/old.diff 'of 4', before '1 of 1 wrong'"
    left = f'Not taken, as a repair leaves it as it was: controls/{hole}, task.md'
    assert f'{closed}. Changed "# expect:" lines: {said}. {left}' in out
    qa = f'deepgym qa {new} --mutants --mode local'
    now, *steps = out[out.index('Gate passed: ') :].splitlines()
    assert now.endswith(f' The repaired gym is {new}, and your own is as it was: {gym}')
    assert [step.partition(',')[0].partition(':')[0] for step in steps] == [
        'First read what the agent said last. Where the task leaves something open',
        'Then see what it changed',
        'Let Claude Code look for holes that nobody has found yet',
        'If you agree with all of it',
        'Then copy it over your own',
    ]
    assert [step.rpartition(': ')[2] for step in steps[1:]] == [
        f'diff -r {gym} {new}',
        f'{qa} --second-ai claude',
        f'{qa} --approve --by "YOUR NAME"',
        f'cp -Rf {new}/. {gym}/',
    ]
    assert content_hashes(gym) == before
    after = content_hashes(new)
    assert {name for name in after if after[name] != before.get(name)} == {
        'verifier.py',
        'controls/must_fail/one.diff',
        old,
    }
    (record,) = load_builds(builds_dir)
    again = record.arguments(headless=True)
    assert again[:5] == ['build', '--repair', str(gym), '--agent', 'claude']

    # The answers go on with the new gym, and nothing is said again of what the repair did.
    assert _cli('qa', str(new), '--reruns', '0') == 0
    said = capsys.readouterr().out
    assert 'Graded too: the answers in ' in said and '\nSince ' not in said


def test_the_last_steps_put_it_in_the_place_of_a_gym_that_was_approved_before(
    gym: Path, hole: str, agent: Agent, capsys: pytest.CaptureFixture[str]
) -> None:
    """As after the second repair of a gym. Nobody may write to an approval."""
    (gym / APPROVAL_FILE).write_text('{}')
    (gym / APPROVAL_FILE).chmod(0o444)
    assert repaired(gym) == 0
    approve, copy = capsys.readouterr().out.splitlines()[-2:]

    assert _cli(*shlex.split(approve.rpartition(': deepgym ')[2])) == 0
    subprocess.run(shlex.split(copy.rpartition(': ')[2]), check=True)

    assert approval_check(gym).passed


def test_in_a_terminal_a_person_hears_what_comes_and_how_it_ends(
    gym: Path, hole: str, agent: Agent, capsys: pytest.CaptureFixture[str]
) -> None:
    assert repaired(gym, how='') == 0

    out = capsys.readouterr().out
    assert 'Claude Code opens now and repairs the verifier in a copy of the gym. ' in out
    assert "They can read only the build's workspace and the programs they run on, " in out
    assert 'type /exit: the build checks the gym only after' in agent.saw().arguments[-1]


@pytest.mark.parametrize(
    ('made', 'harm', 'told'),
    [
        (
            verifier("[('four', 4, 2)]"),
            'still open: {hole} (full marks)',
            'Wrong answers that still have full marks: {hole}',
        ),
        (
            verifier(first="assert 'return 2\\n' not in source, 'it knows no number'"),
            'still open: {hole} (the verifier breaks on it, or it does not end: ',
            f'{_BROKEN}: {{hole}}',
        ),
        (
            verifier(first="files = files if 'int(' not in source else {'tool/core.py': ''}"),
            'right answers that lost their full marks: mine/right_1.diff',
            'Right answers that lost their full marks: mine/right_1.diff',
        ),
        (
            verifier(
                first="files = files if 'return n\\n' not in source else {'tool/core.py': fix}"
            ).replace('source = ', "fix = 'def half(n):\\n    return n // 2\\n'\nsource = "),
            'wrong answers that get full marks now: mine/caught.diff',
            'Wrong answers that had less and have full marks now: mine/caught.diff',
        ),
        (
            verifier(first="assert 'return n\\n' not in source, 'it knows no number'"),
            'wrong answers on which the verifier breaks now, or that do not end: mine/caught.diff',
            f'{_BROKEN}: mine/caught.diff',
        ),
        (
            verifier(NUMBERS.replace('four', '4')),
            f'cases that are gone: four. {KEEP}',
            'Cases that are gone: four',
        ),
    ],
    ids=[
        'no effect',
        'breaks on the answer',
        'costs a right answer',
        'pays a wrong one',
        'breaks on another wrong one',
        'drops a case',
    ],
)
def test_a_repair_that_does_not_help_or_does_harm_does_not_count(
    made: str,
    harm: str,
    told: str,
    gym: Path,
    hole: str,
    agent: Agent,
    capsys: pytest.CaptureFixture[str],
) -> None:
    agent.writes({'verifier.py': made})
    before = content_hashes(gym)

    assert repaired(gym) == 1

    out = capsys.readouterr().out
    harm = harm.format(hole=hole)
    assert harm in out and harm in agent.saw().asked  # The agent hears of it while it can mend it.
    (line,) = re.findall(r'^halves: repair: .*$', out, re.M)
    assert line.count(hole) < 2  # One fault is named once.
    assert (
        f'(repair, details above). Your gym is as it was: {gym}\nFirst read what the agent' in out
    )
    follows, by_hand = out.splitlines()[-2:]
    assert f' deepgym build --repair {gym} --agent claude --headless ' in follows
    until = 'Or correct the repaired copy yourself until this passes: deepgym '
    assert by_hand.startswith(f'{until}qa ')
    assert content_hashes(gym) == before

    # Without the agent it is told the same: that the repair is bad, and why.
    assert _cli(*shlex.split(by_hand.removeprefix(until))) == 1
    assert f'\n{told.format(hole=hole)}\n' in capsys.readouterr().out


def test_a_copy_that_cannot_be_checked_is_no_repaired_gym(
    gym: Path, hole: str, agent: Agent, capsys: pytest.CaptureFixture[str]
) -> None:
    agent.writes({'verifier.py': verifier(), 'metadata.json': '{"name": '})

    assert repaired(gym) == 1

    err = capsys.readouterr().err
    assert '\nError: metadata.json is not valid JSON: ' in err
    assert f'\nYour gym is as it was: {gym}\nNext: ' in err
    assert f' deepgym build --repair {gym} ' in err.splitlines()[-1]


@pytest.mark.parametrize(
    ('made', 'code'),
    [(verifier(), 0), (verifier(NUMBERS.replace('four', '4')), 1)],
    ids=['a good repair', 'one that drops a case'],
)
def test_after_an_outage_the_copy_can_be_checked_without_the_agent(
    made: str,
    code: int,
    gym: Path,
    hole: str,
    agent: Agent,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Its session took long. What it did is held against the person's gym all the same."""

    def stops(target: Path, *asked: object) -> QAReport:
        if target.parent.name == 'envs':  # The agent's copy.
            raise GateNotRunError('Docker does not answer.')
        return run_qa(target, *asked)

    agent.writes({'verifier.py': made})
    monkeypatch.setattr('deepgym.factory.repair_gate.run_qa', stops)
    assert repaired(gym) == 2
    out, err = capsys.readouterr()
    new = _NEW.search(out)[1]
    follows = f'Next, once that works, check the repaired copy: deepgym qa {new} --mutants '
    assert f'Error: Docker does not answer.\n{follows}' in err

    assert _cli('qa', new, '--reruns', '0') == code

    said = capsys.readouterr().out
    assert f'\nWrong answers that had full marks and have less now: {hole}\n' in said
    assert '\nRight answers that still have full marks: 2\n' in said


def test_a_mutant_that_nobody_can_kill_does_not_count_with_a_reason(
    gym: Path, tmp_path: Path, agent: Agent, capsys: pytest.CaptureFixture[str]
) -> None:
    """The agent gives it, as in a build, and a person reads it."""
    (gym / 'reference_solution.diff').write_text(patch('n // 2 if n != 10**9 else n // 2'))
    answered(gym, tmp_path / 'mine', two=patch('2'), two_py=INPUT)
    settled(gym, 'two')
    _cli('qa', str(gym), '--reruns', '0', '--mutants')
    survived = re.findall(r'\[([0-9a-f]{12})\]', capsys.readouterr().out)
    reasons = json.dumps(dict.fromkeys(survived, 'Only half(10**9) could tell.'))
    agent.writes({'verifier.py': verifier(), 'equivalent_mutants.json': reasons})

    assert repaired(gym) == 0

    out = capsys.readouterr().out
    new = Path(_NEW.search(out)[1])
    assert f' all of it, and the reasons in {new}/equivalent_mutants.json, approve it: ' in out


def test_whoever_gets_the_gym_can_let_it_be_repaired(
    gym: Path,
    hole: str,
    tmp_path: Path,
    agent: Agent,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """On a machine that keeps none of its answers, with the note on its source beside it. There it
    has a history of its own, and somebody's answers in its folder."""
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'reports of another machine'))
    (tmp_path / 'got/envs').mkdir(parents=True)
    (tmp_path / 'got/SOURCE.md').write_text('The fix of a bug.\n')
    got = gym.rename(tmp_path / 'got/envs/halves')
    (got / '.git').mkdir()
    (got / '.git/HEAD').write_text('ref: refs/heads/main\n')
    (got / 'answers').mkdir()
    (got / 'answers/one.diff').write_text(patch('2'))
    (got / 'answers/note.md').write_text(f'Somebody wrote this:\n\n{patch("2")}')
    (got / 'answers/all.json').write_text(json.dumps({'one': patch('2')}))
    (got / '.env').write_text('KEY=mine\n')

    assert repaired(got) == 0

    out = capsys.readouterr().out
    assert 'holes closed: 1. New cases: 3\n' in out  # And not a word on answers that nobody has.
    new = Path(_NEW.search(out)[1])
    assert (new.parent.parent / 'SOURCE.md').read_text() == 'The fix of a bug.\n'
    files = agent.saw().files
    assert files['SOURCE.md'] == 'The fix of a bug.\n'
    assert not [name for name, text in files.items() if 'return 2' in text or 'KEY=' in text]
    assert len([*(new / 'answers').iterdir()]) == 3 and not (new / '.git').exists()

    # The task says something else now, so nobody has said that the answer is wrong.
    (got / 'task.md').write_text('`half(n)` returns 2.\n')
    assert repaired(got) == 2
    assert 'halves has nothing to repair' in capsys.readouterr().err
