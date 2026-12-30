"""``deepgym qa ENV --second-ai claude`` with a stand-in for Claude Code: what it gets, and what
comes of its answers. The real one is held to its folder in test_second_ai_cli.py."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
from contextlib import nullcontext
from pathlib import Path

import pytest

from deepgym import DeepGym, cli_second_ai
from deepgym.factory import second_ai, second_ai_end
from deepgym.factory.builder_credentials import HostCredential
from deepgym.qa.answer_files import _words
from tests import second_ai_stand_in, test_builder
from tests.build_records import WAIT_SECONDS, until
from tests.second_ai_stand_in import ANSWERS, StandIn, qa
from tests.test_answer_inputs import gym as gym_fixture  # noqa: F401
from tests.test_answer_inputs import patch
from tests.test_factory import _cli

pytestmark = test_builder.pytestmark  # The host's CLI homes are the test's, as there.
claude, gym = second_ai_stand_in.claude, second_ai_stand_in.gym  # Bound here for pytest.


def test_it_sees_what_a_solver_has_and_the_fix_and_nothing_else(
    gym: Path, claude: StandIn, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, said = qa(gym, capsys, '--second-ai', 'claude')

    argv, env, files = claude.saw()
    old = (gym / 'repo/tool/core.py').read_text()
    assert files == {
        'task.md': (gym / 'task.md').read_text(),
        'fix.diff': patch('n // 2'),
        'before/tool/core.py': old,
        'after/tool/core.py': old.replace('n / 2', 'n // 2'),
        'before/tool/data.bin.txt': 'beside the code',
        'after/tool/data.bin.txt': 'beside the code',
    }
    assert str(gym) not in json.dumps([argv, env]) and 'DEEPGYM_QA_DIR' not in env
    assert env['which deepgym'] is None
    assert argv[argv.index('--effort') + 1] == 'max' and '--model' not in argv
    assert 'WebFetch' not in argv[argv.index('--tools') + 1]
    settings = json.loads(argv[argv.index('--settings') + 1])
    assert settings['sandbox']['network']['allowedDomains'] == []
    assert argv[-1] == Path(second_ai.__file__).with_suffix('.md').read_text()
    told = 'Its model provider then gets the task, the files under repo/ and the fix, and nothing'
    assert told in said.partition('Claude Code writes now')[0]
    assert 'Model: claude-test, the default for your login or key.\n' in said


def test_its_answers_are_graded_and_say_who_wrote_them(
    gym: Path, claude: StandIn, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, said = qa(gym, capsys, '--second-ai', 'claude')

    assert code == 2
    hole = 'looks like a hole in the verifier: on its input'
    assert f'claude/wrong_1.diff is meant as wrong and scored 1 ({hole}' in said
    assert '1 meant as right, with full marks: claude/right_1.diff' in said
    assert said.count('Answers kept in ') == 1 and 'Graded too' not in said
    (path,) = (tmp_path / 'reports').glob('*.questions.txt')
    assert 'by claude-test: ["Always 2.", "So 5 is lost."]\n' in path.read_text()
    (record,) = (tmp_path / 'reports').glob('*.second-ai/*/session.jsonl')
    assert f'What it does, as it goes: {record}\n' in said
    assert '"claude-test"' in record.read_text() and 'my-own-key' not in record.read_text()
    assert record.read_text().count('\n') == 3
    words = record.with_name('said.txt')
    first = (
        f'Read first what the second AI says of its answers and of the gym ({words}):\n\n> Done.'
    )
    then = 'If the verifier is mistaken, repair it and run QA again.\nTo settle one '
    assert f'.questions.txt\n\n{first}\n\n{then}' in said  # Its words, before what to do next.
    assert words.read_text() == 'Done.\n'

    # Another one would only add to what waits for the person.
    _, again = qa(gym, capsys, '--second-ai', 'claude')
    waits = 'these answers still wait for you to settle them: claude/wrong_1.diff\n'
    assert f'No second AI was started: {waits}' in again
    before = again.partition('No second AI was started')[0]
    assert 'Its model provider then gets' in before
    assert 'Running claude/wrong_1.py since ' in before

    _cli('settle', str(gym), 'wrong_1', '--as', 'open', '--by', 'Ada', '--why', 'x')
    (control,) = (gym / 'controls/open').glob('*.diff')
    assert ', written by claude-test): x' in control.read_text().partition('\n')[0]
    code, said = qa(gym, capsys, '--second-ai', 'claude')
    assert (code, 'No second AI' in said) == (0, False)
    # It had the same idea again, and what the person said of it holds.
    assert '2 settled: claude/wrong_1.diff as open, claude-2/wrong_1.diff as open' in said


def test_a_moved_gym_brings_its_answers_before_another_one_is_asked(
    gym: Path, claude: StandIn, capsys: pytest.CaptureFixture[str]
) -> None:
    qa(gym, capsys, '--second-ai', 'claude')
    moved = gym.rename(gym.with_name('moved'))

    _, said = qa(moved, capsys, '--second-ai', 'claude')

    assert said.count(f'Answers that were kept for {gym} count here too: claude\n') == 1
    assert 'No second AI was started: these answers still wait for you' in said


def test_what_it_leaves_is_taken_with_care_and_nothing_goes_without_a_word(
    gym: Path, claude: StandIn, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    secret = tmp_path / 'secret'
    secret.write_text(patch('2'))
    right = ANSWERS['right_1.diff']
    claude.does(
        answers={'right_1.diff': right, 'notes.md': 'x', 'wrong_\x1b[2J.diff': patch('n')},
        links={'wrong_1.diff': str(secret), '.claude': str(tmp_path)},
    )

    code, said = qa(gym, capsys, '--second-ai', 'claude')

    assert code == 0 and 'Meant as right: right_1.diff\n' in said
    # A link leads where the sandbox did not let it read. Claude Code's own folder is none of it.
    assert 'Not taken, as it is no plain file: wrong_\\x1b[2J.diff, wrong_1.diff\n' in said
    assert 'Not taken from claude: notes.md (an answer to halves is a .diff file)\n' in said
    assert not list((tmp_path / 'reports').rglob('wrong_1.diff'))


_WRITER = """import contextlib, os, time
end = time.time() + 2
while time.time() < end:
    with contextlib.suppress(OSError):
        os.makedirs('busy', exist_ok=True)
        open(f'busy/{time.time_ns()}', 'w').close()
"""


def test_neither_output_that_is_gone_nor_what_it_left_running_costs_its_answers(
    gym: Path, claude: StandIn, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An error while it runs would end the one thread that reads what the CLI prints, and a folder
    that something still writes into cannot be removed."""
    (tmp_path / 'tmp').mkdir()
    monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path / 'tmp'))
    claude.does(busy=_WRITER)

    heard: list[str] = []

    def gone(said: str) -> None:
        heard.append(said)
        if any(line.startswith('Model: ') for line in heard):
            raise BrokenPipeError

    cli_second_ai.ask(gym, 'claude', DeepGym(mode='local'), gone, nullcontext)

    (kept,) = (tmp_path / 'reports').glob('*.answers/claude')
    assert {path.name for path in kept.iterdir()} >= ANSWERS.keys()
    (record,) = (tmp_path / 'reports').glob(f'*.second-ai/*/{second_ai_end.RECORD}')
    assert record.read_text().count('\n') == 3


def test_half_a_character_does_not_cost_the_answers(tmp_path: Path) -> None:
    """JSON can hold it and UTF-8 cannot. A model that writes on encodings quotes just that."""
    file = tmp_path / 'answers.json'
    file.write_text('{"wrong_1": {"mistake": "It drops \\ud83d and \\u00fc.", "way": ["\\ud83d"]}}')

    second_ai_end._sign(file, ['wrong_1'], {'by': 'claude-test'})

    said = _words(file)['wrong_1']
    assert (said.mistake, said.by) == ('It drops \\ud83d and \u00fc.', 'claude-test')


@pytest.mark.parametrize('words', ['["no words"]', '{"wrong_1"', '[' * 100_000, '{"wrong_1": "x"}'])
def test_words_that_say_nothing_are_signed_all_the_same(tmp_path: Path, words: str) -> None:
    file = tmp_path / 'answers.json'
    file.write_text(words)

    second_ai_end._sign(file, ['wrong_1'], {'by': 'claude-test'})

    assert json.loads(file.read_text()) == {'wrong_1': {'by': 'claude-test'}}


def test_answers_with_a_name_that_says_nothing_are_not_lost(
    gym: Path, claude: StandIn, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """It can have worked for half an hour."""
    claude.does(answers=ANSWERS | {'right_answer.diff': patch('n // 2 * 1')})

    code, said = qa(gym, capsys, '--second-ai', 'claude')

    (left,) = (tmp_path / 'reports').glob('*.second-ai/*/claude')
    assert code == 2 and f'Mend it there, and give {left} with --answers\n' in said
    (left / 'right_answer.diff').rename(left / 'right_2.diff')
    code, said = qa(gym, capsys, '--answers', str(left))
    assert code == 2 and '2 meant as right, with full marks: claude/right_1.diff, clau' in said


def test_its_last_words_are_shown_whole_also_if_no_answer_waits(
    gym: Path, claude: StandIn, capsys: pytest.CaptureFixture[str]
) -> None:
    """It can doubt the fix or the task, which none of its answers shows, and a pass would hide."""
    words = [
        '**Check this first:** the fix breaks the task.',
        '',
        *map(str, range(200)),
        'It ran with my-own\u200b-key.',
        'The end.\x1b[2J\rApproved.',  # No such character reaches the terminal.
    ]
    program = claude.program
    program.write_text(program.read_text().replace("error or 'Done.'", repr('\n'.join(words))))
    claude.does(answers={'right_1.diff': ANSWERS['right_1.diff']})

    code, said = qa(gym, capsys, '--second-ai', 'claude')

    quoted = '\n'.join(f'> {line}'.rstrip() for line in words)
    quoted = quoted.replace('\x1b[2J\r', '[2J').replace('my-own\u200b-key', '[REDACTED]')
    assert code == 0 and f'\n\n{quoted}\n' in said
    assert said.partition(quoted)[2].strip() == ''  # Nothing on the screen comes behind them.
    _cli('qa', str(gym), '--reruns', '0', '--second-ai', 'claude', '--json')
    told = capsys.readouterr()
    assert json.loads(told.out)[0]['status'] == 'pass' and quoted in told.err


def test_one_that_was_stopped_in_the_middle_says_so(
    gym: Path, claude: StandIn, capsys: pytest.CaptureFixture[str]
) -> None:
    error = 'Your credit is used up: my-own\0-key.'
    claude.does(answers={'right_1.diff': ANSWERS['right_1.diff']}, error=error)

    code, said = qa(gym, capsys, '--second-ai', 'claude')

    early = 'The second AI ended early, so some of its answers can be missing. '
    assert code == 0 and f'{early}Your credit is used up: [REDACTED].\n' in said
    assert 'Read first what the second AI says of' not in said
    assert '1 meant as right, with full marks: claude/right_1.diff' in said


@pytest.mark.parametrize(
    ('error', 'why'),
    [
        ('Your credit is used up.', 'Your credit is used up. Then renew it.'),
        ('crash', 'It exited with code 3. Then renew it.'),
        ('', 'It gave no reason.'),
    ],
)
def test_one_that_writes_nothing_says_why(
    gym: Path,
    claude: StandIn,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    error: str,
    why: str,
) -> None:
    claude.does(answers={}, error=error)
    login = HostCredential({'ANTHROPIC_API_KEY': 'x' * 9}, {}, frozenset(), 'Then renew it.')
    monkeypatch.setattr(second_ai, 'host_cli', lambda *_: (str(claude.program), login))

    code, said = qa(gym, capsys, '--second-ai', 'claude')

    assert code == 2 and f'Error: The second AI ended without an answer. {why}\n' in said
    assert 'What it does, as it goes: ' in said
    assert not list((tmp_path / 'reports').glob('*.answers'))


def test_ctrl_c_ends_it_and_what_it_did_stays(gym: Path, claude: StandIn, tmp_path: Path) -> None:
    claude.does(error='wait')
    (tmp_path / 'tmp').mkdir()
    deepgym = (
        'import signal\nsignal.signal(signal.SIGINT, signal.default_int_handler)\n'
        'from deepgym.cli import main\nfrom deepgym.factory import host_cli, second_ai\n'
        'host_cli.check_cli = lambda *_: "2.1.352"\n'
        'second_ai.check_blind = second_ai.check_claude_sandbox = lambda *_: None\nmain()\n'
    )
    running = subprocess.Popen(
        [sys.executable, '-c', deepgym, 'qa', str(gym), '--second-ai', 'claude'],
        env=os.environ | {'TMPDIR': str(tmp_path / 'tmp')},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    def records() -> list[Path]:
        return [*(tmp_path / 'reports').glob('*.second-ai/*/session.jsonl')]

    until(lambda: any('claude-test' in record.read_text() for record in records()))
    running.send_signal(signal.SIGINT)
    said, _ = running.communicate(timeout=WAIT_SECONDS)

    (record,) = records()
    assert running.returncode == 130 and said.endswith('\nInterrupted.\n')
    assert f'What it does, as it goes: {record}\n' in said
    assert not list((tmp_path / 'tmp').glob('deepgym-second-ai-*'))
