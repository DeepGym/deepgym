"""``deepgym screen`` ends with the command that settles a model's answer, for whoever finds one
right that got less than full marks."""

from __future__ import annotations

import shlex
import sys
from pathlib import Path

import pytest

from deepgym.cli_settle import how_to_settle
from deepgym.core import DeepGym
from deepgym.registry import load_environment_dir
from deepgym.traces import write_trace
from tests.claude_answers import answer, own_claude, started
from tests.single_turn_support import single_turn
from tests.test_factory import _cli
from tests.test_qa_answers import _ADD, _SWAPPED, _ZERO
from tests.test_qa_answers import gym as gym_fixture  # noqa: F401
from tests.test_screen_own_claude import host, screen  # noqa: F401

_SAYS = 'If you find an answer right that got less than full marks, settle it. For the first one: '


@pytest.fixture
def gym(gym_fixture: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:  # noqa: F811
    monkeypatch.setenv('DEEPGYM_TRACES_DIR', str(tmp_path / 'traces'))
    return gym_fixture


def _said(
    gym: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    *how: str,
) -> tuple[list[str], list[dict]]:
    """What a screen of *gym* says to somebody at a terminal, and its rows."""
    monkeypatch.setattr(sys.stderr, 'isatty', lambda: True)
    _, rows, _ = screen(gym, '--attempts', '2', *how)
    return capsys.readouterr().err.splitlines(), rows


@pytest.mark.usefixtures('registry_cache')
@pytest.mark.parametrize('registered', [False, True])
def test_the_command_that_a_screen_prints_settles_the_answer(
    gym: Path,
    host: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    registered: bool,
) -> None:
    own_claude(host, [*started(), *answer(_SWAPPED)])
    if registered:
        _cli('register', str(gym))
    named = 'local/sums' if registered else str(gym)

    said, ((row),) = _said(named, monkeypatch, capsys)

    run = row['attempts'][0]['trace_id'][:8]
    (command,) = (line.removeprefix(_SAYS) for line in said if line.startswith(_SAYS))
    assert command == f'deepgym settle {named} {run} --as right --by NAME --why TEXT'
    assert said.index(_SAYS + command) == len(said) - 2  # How to compare models comes last.
    assert _cli(*shlex.split(command)[1:]) == 0
    (control,) = (gym / 'controls/must_pass').iterdir()
    assert control.name.startswith(f'run_{run}-') and control.read_text().endswith(_SWAPPED)
    assert 'written by claude-haiku-5-5 in run ' in control.read_text()


@pytest.mark.parametrize(
    ('of', 'text', 'stop'),
    [
        ('mine', _ADD, 'end_turn'),
        ('mine', _ZERO, 'max_tokens'),
        ('mine', _ZERO.replace('\n', '\r\n'), 'end_turn'),
        ("DeepGym's", _ZERO, 'end_turn'),
    ],
    ids=['solved', 'cut off', 'no control keeps it', 'a gym that is a part of DeepGym'],
)
def test_a_screen_without_an_answer_to_settle_says_nothing_of_it(
    gym: Path,
    host: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    of: str,
    text: str,
    stop: str,
) -> None:
    own_claude(host, [*started(), *answer(text, stop)])

    said, _ = _said(str(gym) if of == 'mine' else 'fizzbuzz', monkeypatch, capsys)

    assert said and not any('settle' in line for line in said)


def test_the_first_answer_that_can_be_settled_is_named(gym: Path, local_dg: DeepGym) -> None:
    trace, grade = single_turn(local_dg, load_environment_dir(gym), _SWAPPED)
    write_trace(trace)
    there = {'trace_id': trace.trace_id, 'score': grade.score, 'reason': None, 'truncated': False}
    no_answers = [{'score': None}, {'score': 1.0}, {'reason': 'refusal'}, {'truncated': True}]
    rows = [
        {'task_id': str(gym.with_name('gone')), 'attempts': [there]},
        {'task_id': f'{gym.with_name("gyms.py")}:SUMS', 'attempts': [there]},
        {'task_id': 'humaneval/0', 'attempts': [there]},
        {'task_id': str(gym), 'attempts': [there | other for other in no_answers]},
    ]

    assert how_to_settle(rows) is None

    last = {'task_id': str(gym), 'attempts': [there | {'trace_id': '0' * 32}, there]}
    assert f'deepgym settle {gym} {trace.trace_id[:8]} --as right' in how_to_settle([*rows, last])
