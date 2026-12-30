"""What a script shows of a wrong answer to a Harbor task: it runs after that answer, after the
task's solution and after each right answer."""

from __future__ import annotations

import json
import os
import secrets
import shutil
import subprocess
import sys
from contextlib import AbstractContextManager, nullcontext
from itertools import count
from pathlib import Path

import pytest

from deepgym.core import DeepGym
from deepgym.exceptions import SandboxError
from deepgym.factory.second_ai_end import hand_over
from deepgym.harbor import HarborEnvironment
from deepgym.harbor.agent import DEFAULT_AGENT_TIMEOUT_S, AgentRun
from deepgym.models import RunResult
from deepgym.qa import harbor_shows
from deepgym.qa.answer_files import WORDS, read_answers
from deepgym.qa.answer_inputs import ANSWER, FIX, Printed, Shown
from deepgym.qa.answer_questions import Question, questions
from deepgym.qa.control_files import read_controls
from deepgym.sandbox import error_result
from tests.provider_outages import DOWN
from tests.test_factory import _cli
from tests.test_harbor_task_config import task_folder
from tests.test_qa_harbor_report import _ran

_SUM = """cat > sum.sh <<'END'
awk '{n += $1} END {print n}' "$1"
END
"""
_LOOP = """cat > sum.sh <<'END'
while read x; do n=$((n + x)); done < "$1"
echo "$n"
END
exit 0
"""
_FIRST_TWO = """cat > sum.sh <<'END'
head -n 2 "$1" | awk '{n += $1} END {print n}'
END
exit 0
"""
_THREE = "printf '1\\n2\\n3\\n' > three.txt\nsh sum.sh three.txt\n"
_BESIDE = 'cat notes.txt\n'
_NO_TOOL = 'the script\n(exit 127: the script: line 1: no-such-tool: command not found)'
_SIX = 'mark 0 Ngo=  x\n'
_CUT = 'what it printed did not come back whole'


@pytest.fixture
def task(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A task for a script that adds up a file. Its tests have a file with two lines alone. Each
    machine of its agents is a new folder here."""
    folder = task_folder(tmp_path / 'sums', '[environment]\ndocker_image = "fixture"\n')
    (folder / 'solution').mkdir()
    (folder / 'solution/solve.sh').write_text(f'{_SUM}exit 0\n')
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'reports'))
    monkeypatch.setenv('SECONDS', '500')  # Bash counts on from there, as after a long answer.
    number = count()

    def agent(env: HarborEnvironment, dg: DeepGym, script: str) -> AgentRun:
        place = tmp_path / f'machine-{next(number)}'
        (place / 'solution').mkdir(parents=True)
        (place / 'notes.txt').write_text('keep me\n')
        if script.startswith(env.reference_solution):
            script = script.replace('/solution', f'{place}/solution', 1)
        ran = subprocess.run(
            ['bash', '-c', script], cwd=place, input='typed\n', capture_output=True, text=True
        )
        return AgentRun(b'', str(place), False, ran.returncode, output=ran.stdout + ran.stderr)

    def graded(env: HarborEnvironment, dg: DeepGym, answer: str, **_: object) -> RunResult:
        solves = answer in (env.reference_solution, _LOOP, _FIRST_TWO)
        return _ran(1 if solves else 0, None)

    monkeypatch.setattr(HarborEnvironment, 'run_agent_phase', agent)
    monkeypatch.setattr(HarborEnvironment, 'run_with_deepgym', graded)
    return folder


def _show(task: Path, script: str, answer: str = _FIRST_TWO, **known: str) -> Shown:
    env, dg = HarborEnvironment.from_dir(task), DeepGym(mode='local')
    asked = {'mine/wrong.sh': (script, answer)}
    return harbor_shows.compare(env, dg, asked, known or {'right_1': _LOOP})['mine/wrong.sh']


@pytest.mark.parametrize(
    ('script', 'answer', 'meaning', 'solution'),
    [
        (_THREE, _FIRST_TWO, 'changed', '6'),
        (_BESIDE, f'rm notes.txt\n{_LOOP}', 'hole', 'keep me'),
        (_BESIDE, _FIRST_TWO, 'nothing', 'keep me'),
        ('cat; echo end\n', _FIRST_TWO, 'nothing', 'end'),  # It gets nothing on stdin.
        ('echo $$\n', _FIRST_TWO, 'unclear', None),
        (f'{_THREE}exit 3\n', _FIRST_TWO, 'unclear', '6\n(exit 3)'),
        ('exit 124\n', _FIRST_TWO, 'unclear', '(exit 124)'),  # As after a timeout(1) of its own.
        ('echo "$0"; no-such-tool\n', _FIRST_TWO, 'unclear', _NO_TOOL),
    ],
)
def test_a_script_says_what_only_this_answer_leaves(
    task: Path, script: str, answer: str, meaning: str, solution: str | None
) -> None:
    shown = _show(task, script, answer)

    assert not shown.problem and shown.meaning == meaning, shown
    assert solution is None or shown.printed[FIX].text == solution
    assert all('/tmp.' not in seen.text for seen in shown.printed.values())  # Where it lies.


@pytest.mark.parametrize('failing', ['the answer', "the task's solution", 'right_1'])
def test_what_a_script_leaves_that_failed_there_shows_nothing(task: Path, failing: str) -> None:
    """As one can whose download fails now and then."""
    failed = _FIRST_TWO.replace('exit 0', 'exit 6')
    if failing == "the task's solution":
        (task / 'solution/solve.sh').write_text(failed)
    right = failed if failing == 'right_1' else _LOOP

    shown = _show(task, _THREE, failed if failing == 'the answer' else _FIRST_TWO, right_1=right)

    why = f'after {failing}, which itself ended with exit 6'
    assert shown.in_short == f'its .show.sh gave no result: {why}'


@pytest.mark.parametrize(
    ('program', 'calls'), [('mktemp', 0), ('mktemp', 1), ('mktemp', 2), ('base64', 0)]
)
def test_a_machine_without_room_for_the_script_shows_nothing(
    task: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, program: str, calls: int
) -> None:
    """As after an answer that deletes /tmp or fills the disk. After this one *program* works for so
    many more *calls*."""
    fails = tmp_path / 'bin' / program
    fails.parent.mkdir()
    fails.write_text(
        '#!/bin/bash\nif [ -e calls ]; then read n < calls\n'
        f'[ $n -gt 0 ] || {{ echo "{program}: no room" >&2; exit 1; }}\n'
        'echo $((n - 1)) > calls; fi\n'
        f'exec /usr/bin/{program} "$@"\n'
    )
    fails.chmod(0o755)
    monkeypatch.setenv('PATH', f'{fails.parent}:{os.environ["PATH"]}')

    shown = _show(task, _THREE, f'echo {calls} > calls\n')

    assert shown.in_short == f'its .show.sh gave no result: after the answer, {program}: no room'


def test_nothing_that_an_answer_prints_is_taken_for_the_script(
    task: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(secrets, 'token_hex', lambda _: 'mark')
    forged = 'echo "mark 0 MAo= MAo= x"\n'

    shown = _show(task, _THREE, f'{forged}{forged.strip()} >&2\n{_FIRST_TWO}')

    assert shown.printed[ANSWER] == Printed(text='3', ended=True, steady=True)


def test_a_right_answer_that_differs_too_leaves_it_to_a_person(task: Path) -> None:
    assert _show(task, _THREE, right_1=_LOOP, right_2=_FIRST_TWO).meaning == 'question'


def test_a_mac_gets_no_word_on_a_mode_that_grades_no_harbor_task(
    task: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    question = Question(title='', path=task / 'wrong.sh', shown=_show(task, _BESIDE))
    monkeypatch.setattr(sys, 'platform', 'darwin')

    text = questions('sums', [question])

    end = f'the answer.\nThe answer: {task}/wrong.sh\nIts .show.sh: {task}/wrong.show.sh\n'
    assert text.endswith(f'So this script does not show what is wrong with {end}')


def test_a_long_check_can_say_which_script_it_waits_for(task: Path) -> None:
    env, waits = HarborEnvironment.from_dir(task), []

    def watch(name: str) -> AbstractContextManager[object]:
        waits.append(name)
        return nullcontext()

    asked = {'mine/wrong.sh': (_THREE, _FIRST_TWO)}
    harbor_shows.compare(env, DeepGym(mode='local'), asked, {}, watch)

    assert waits == ['mine/wrong.show.sh']


def test_its_machine_has_time_for_the_script_and_hands_nothing_in(
    task: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, asked = HarborEnvironment.run_agent_phase, set()

    def agent(env: HarborEnvironment, dg: DeepGym, script: str) -> AgentRun:
        asked.add((env.harbor_task.agent_timeout_sec, env.harbor_task.artifacts))
        return run(env, dg, script)

    monkeypatch.setattr(HarborEnvironment, 'run_agent_phase', agent)

    assert not _show(task, _THREE).problem
    assert asked == {(DEFAULT_AGENT_TIMEOUT_S + 2 * 120, ())}


@pytest.mark.parametrize(
    ('left', 'why'),
    [
        (AgentRun(b'', '/app', True, None), 'it did not come to an end'),
        (AgentRun(b'', '/app', False, 1, output='4\nbase64: not found\n'), 'base64: not found'),
        (AgentRun(b'', '/app', False, 143), 'all that ran there ended with exit 143'),
        (AgentRun(b'', '/app', False, 0, output=_SIX), _CUT),
        (AgentRun(b'', '/app', False, 0, output=f'{_SIX}mark 0 Ng\ntick\no=  x'), _CUT),
        (AgentRun(b'', '/app', False, 0, output=f'{_SIX}mark 0 N  x'), _CUT),
        (error_result(DOWN), str(DOWN)),
        (error_result(SandboxError('it is gone\nand more')), 'it is gone'),
    ],
)
def test_a_machine_that_was_lost_shows_nothing(
    task: Path, monkeypatch: pytest.MonkeyPatch, left: AgentRun | RunResult, why: str
) -> None:
    monkeypatch.setattr(HarborEnvironment, 'run_agent_phase', lambda *_, **__: left)
    monkeypatch.setattr(secrets, 'token_hex', lambda _: 'mark')

    shown = _show(task, _THREE)

    assert shown.meaning == 'unclear'
    assert shown.in_short == f'its .show.sh gave no result: with the task untouched, {why}'
    text = questions('sums', [Question(title='', path=task / 'wrong.sh', shown=shown)])
    assert f'\nIts .show.sh gave no result: with the task untouched, {why}. So this' in text


@pytest.mark.skipif(not shutil.which('timeout'), reason='needs timeout(1), which a Mac lacks')
def test_a_script_that_does_not_end_is_stopped(task: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(harbor_shows, '_SECONDS', 1)

    shown = _show(task, 'echo so far\nsleep 60\n')

    assert shown.printed[FIX].text == 'so far\n(no end after 1 seconds)'
    assert shown.in_short == "its .show.sh fails with the task's solution itself"


def test_a_script_that_shows_is_no_answer(tmp_path: Path) -> None:
    answers = tmp_path / 'claude'
    answers.mkdir()
    for name in ('right_1.sh', 'right_1.show.sh', 'wrong_1.sh', 'wrong_1.show.sh', 'lost.show.sh'):
        (answers / name).write_text(f'echo {name}\n')

    hand_over(tmp_path, '.sh', {'by': 'a model'}, '', print)

    assert [*json.loads((answers / WORDS).read_text())] == ['right_1', 'wrong_1']
    right, wrong = read_answers(answers, '.sh')
    assert (right.input, wrong.input) == ('', 'echo wrong_1.show.sh\n')


def test_a_person_reads_what_it_shows_and_settles_the_answer(
    task: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mine = tmp_path / 'mine'
    mine.mkdir()
    files = {'right_1.sh': _LOOP, 'first_two.sh': _FIRST_TWO, 'first_two.show.sh': _THREE}
    for name, text in files.items():
        (mine / name).write_text(text)

    _cli('qa', str(task), '--mode', 'local', '--reruns', '0', '--answers', str(mine))

    out = capsys.readouterr().out
    assert (
        'answers: 1 to settle, as the verifier does not see them as meant:\n'
        '    mine/first_two.sh is meant as wrong and scored 1 (looks like a hole in the verifier, '
        'if the task asks for what its .show.sh shows)\n'
        '  1 meant as right, with full marks: mine/right_1.sh\n'
    ) in out
    (path,) = (tmp_path / 'reports').glob('*.questions.txt')
    kept = next((tmp_path / 'reports').glob('*.answers')) / 'mine'
    assert path.read_text().split('scored 1\n\n', 1)[1] == (
        "Its .show.sh prints this, with the task's solution (-) and with the answer (+):\n\n"
        '    - 6\n    + 3\n\n'
        'Prints something else: the untouched task.\n'
        "Prints the same as the task's solution: mine/right_1.sh.\n"
        "The task's solution changed this, and only this answer does not do it. It is a hole in "
        'the verifier if the task asks for it.\n'
        f'The answer: {kept}/first_two.sh\nIts .show.sh: {kept}/first_two.show.sh\n'
    )

    for word, kind, show, beside in (  # The last word counts.
        ('wrong', 'must_fail', _THREE, 'with its .show.sh beside it'),
        ('open', 'open', _THREE, 'with its .show.sh beside it'),
        ('right', 'must_pass', '', 'without the .show.sh that it had'),
    ):
        why = ('--as', word, '--by', 'Ada', '--why', 'it adds two lines')
        assert _cli('settle', str(task), 'first_two', *why) == 0
        assert f', {beside}\n' in capsys.readouterr().out
        (control,), stray = read_controls(task)
        assert (control.kind, control.input, stray) == (kind, show, [])
