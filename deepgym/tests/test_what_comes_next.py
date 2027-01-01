"""What a command says to whoever sits before it: that its checks run now, or what comes next.
Without a terminal only a build says so."""

from __future__ import annotations

import shlex
from pathlib import Path
from unittest.mock import Mock

import pytest

from deepgym.factory.builder_checks import Reporter
from deepgym.models import Environment
from deepgym.qa import QAReport, run_qa
from deepgym.screen import ScreenAttempt
from tests import repair_stand_in, resume_stand_in, test_builder, test_screen_lines
from tests.build_records import a_report
from tests.repair_stand_in import Agent, repaired
from tests.resume_stand_in import Claude
from tests.test_factory import _cli
from tests.test_screen_lines import _at_a_terminal
from tests.test_screen_own_claude import LOCAL

source = test_builder.source  # The same fixtures, bound here so pytest finds them by name.
claude, gate = resume_stand_in.claude, resume_stand_in.gate
gym_fixture, gym = repair_stand_in.gym_fixture, repair_stand_in.gym
agent, hole = repair_stand_in.agent, repair_stand_in.hole
host_fixture, host = test_screen_lines.host_fixture, test_screen_lines.host
pytestmark = test_builder.pytestmark  # The host's CLI homes are the test's, as there.

_CHECKS = 'DeepGym checks it now, with --mode {}. That can take many minutes.\n'
_RUNNING = 'Running the checks. That can take many minutes.\n'
_RUNS = 'To see the runs, start deepgym console. Their report: '
_COMPARE = 'To compare another model, run the same command with it and --out OTHER.jsonl. Then: '
_TOO_FEW = (
    'To compare another model, screen both with --attempts {} or more: with so few as here, any '
    'difference may be chance.'
)
_TOO_FEW_VERDICTS = (
    'To compare another model, both need at least {} attempts with a verdict{}: with so few as '
    'here, any difference may be chance.'
)


def test_a_build_says_that_its_gym_is_checked_before_that_begins(
    claude: Claude, gate: Mock, capsys: pytest.CaptureFixture[str]
) -> None:
    said = []

    def checks(copy: Path, *, runs: Reporter, **_: object) -> QAReport:
        runs('its files', [], lambda: a_report('pass'))
        said.append((copy, capsys.readouterr().out))
        return a_report('pass')

    claude.works, gate.side_effect = [claude.leaves_a_gym], checks

    assert claude.built() == 0

    ((copy, before),) = said
    assert before.endswith(f'\nGym: {copy}\n{_CHECKS.format("docker")}')


def test_so_does_a_repair(
    gym: Path,
    hole: str,
    agent: Agent,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    said = []

    def checks(target: Path, *asked: object) -> QAReport:
        if '-gym-' not in target.parent.parent.name:  # What the agent is told, first or on the way.
            return run_qa(target, *asked)
        said.append((target, capsys.readouterr().out))
        raise KeyboardInterrupt

    monkeypatch.setattr('deepgym.factory.repair_gate.run_qa', checks)

    assert repaired(gym) == 130

    ((copy, before),) = said
    assert before.endswith(f'\nGym: {copy}\n{_CHECKS.format("local")}')


@pytest.mark.parametrize(
    'options',
    [(), ('--json',), ('--approve', '--by', 'Ann')],
    ids=['table', 'json', 'approve'],
)
@pytest.mark.parametrize('terminal', [True, False], ids=['terminal', 'file'])
def test_qa_says_at_a_terminal_that_its_checks_run(
    terminal: bool,
    options: tuple[str, ...],
    gym: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    said = []

    def checks(*_: object) -> QAReport:
        said.append(capsys.readouterr())
        return a_report('pass')

    monkeypatch.setattr('deepgym.qa.run_qa', checks)
    if terminal:
        _at_a_terminal(monkeypatch)

    _cli(
        'qa', str(gym), '--mode', 'local', *options
    )  # The stand-in report is too short to approve.

    ((out, err),) = said
    assert err.endswith(_RUNNING) if terminal else _RUNNING not in err
    assert _RUNNING not in out + ''.join(capsys.readouterr())


@pytest.mark.usefixtures('registry_cache')
def test_qa_of_a_set_has_said_so_already(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    folders = _new_gyms(tmp_path, 'a', 'b')
    assert _cli('register', '--as', 'mine', *folders) == 0
    monkeypatch.setattr('deepgym.qa.run_qa', lambda *_: a_report('pass'))
    _at_a_terminal(monkeypatch)

    assert _cli('qa', 'mine', '--mode', 'local') == 0

    out, err = capsys.readouterr()
    assert 'Checking 2 environments. The table follows once all are done.\n' in out
    assert _RUNNING not in err


def _new_gyms(folder: Path, *names: str) -> list[str]:
    for name in names:
        assert _cli('new', name, '--kind', 'function', '--dir', str(folder)) == 0
    return [str(folder / name) for name in names]


def _screened(
    *options: str, gyms: tuple[str, ...] = ('fizzbuzz',), attempts: int = 4, model: str = 'haiku'
) -> int:
    asked = (*gyms, '--attempts', str(attempts), '--agent', 'claude-code', '--model', model)
    return _cli('screen', *asked, *LOCAL, *options)


def test_a_screen_ends_with_its_report_and_the_way_to_compare_it(
    host: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _at_a_terminal(monkeypatch)
    first = 'my reports/first model.jsonl'

    assert _screened('--out', first) == 0

    out, err = capsys.readouterr()
    runs, compare = err.splitlines()[-2:]
    assert runs == f'{_RUNS}{first}' and compare.startswith(_COMPARE)
    assert _RUNS not in out and _COMPARE not in out
    assert _screened('--out', 'OTHER.jsonl', model='sonnet') == 0
    capsys.readouterr()
    assert _cli(*shlex.split(compare.removeprefix(_COMPARE))[1:]) == 0
    assert capsys.readouterr().out.startswith('haiku and sonnet did equally well')


@pytest.mark.parametrize('attempts', [1, 4])
@pytest.mark.parametrize(
    'name', ['OTHER.jsonl', './OTHER.jsonl', 'my reports/OTHER.jsonl', 'other.jsonl']
)
def test_the_second_screen_is_not_compared_with_itself(
    name: str,
    attempts: int,
    host: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _at_a_terminal(monkeypatch)
    assert _screened('--out', 'FIRST.jsonl', attempts=attempts) == 0
    assert _screened('--out', name, attempts=attempts, model='sonnet') == 0

    said, _, compare = capsys.readouterr().err.splitlines()[-1].partition(': ')

    assert said == 'To compare it with the first one'
    assert _cli(*shlex.split(compare)[1:]) == 0
    assert capsys.readouterr().out.startswith('haiku and sonnet did equally well')


@pytest.mark.parametrize(
    ('gyms', 'attempts', 'needed'),
    [(('fizzbuzz',), 3, 4), (('fizzbuzz', 'two_sum'), 2, 3), (('fizzbuzz', 'two_sum'), 3, None)],
    ids=['one-few', 'two-few', 'two-enough'],
)
def test_a_screen_says_if_it_is_too_small_to_be_compared(
    gyms: tuple[str, ...],
    attempts: int,
    needed: int | None,
    host: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _at_a_terminal(monkeypatch)

    assert _screened(gyms=gyms, attempts=attempts) == 0

    last = capsys.readouterr().err.splitlines()[-1]
    assert last == _TOO_FEW.format(needed) if needed else last.startswith(_COMPARE)


@pytest.mark.parametrize(
    ('attempts', 'judged', 'needed'),
    [
        (8, {'fizzbuzz': 3}, (4, '')),
        (8, {'fizzbuzz': 3, 'two_sum': 0}, (4, '')),  # As if only the first one was screened.
        (2, {'fizzbuzz': 2, 'two_sum': 1}, (3, ' at each task')),
    ],
    ids=['one', 'one-of-two', 'two'],
)
def test_attempts_without_a_verdict_are_none_for_a_comparison(
    attempts: int,
    judged: dict[str, int],
    needed: tuple[int, str],
    host: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _at_a_terminal(monkeypatch)

    def attempt(task: Environment, _model: str, number: int) -> ScreenAttempt:
        trace = f'{task.name}-{number}'
        if number > judged[task.name]:
            return ScreenAttempt(trace_id=trace, score=None, passed=None, reason='provider_error')
        return ScreenAttempt(trace_id=trace, score=1.0, passed=True)

    monkeypatch.setattr('deepgym.screen_runner.make_runner', lambda *_, **__: attempt)

    assert _screened(gyms=tuple(judged), attempts=attempts) == 0

    assert capsys.readouterr().err.splitlines()[-1] == _TOO_FEW_VERDICTS.format(*needed)


def test_a_gate_does_not_name_a_comparison_that_would_refuse_it(
    host: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _at_a_terminal(monkeypatch)

    assert _screened('--gate') == 0

    assert capsys.readouterr().err.splitlines()[-1] == f'{_RUNS}screen.jsonl'
    assert _cli('compare', 'screen.jsonl', 'screen.jsonl') == 2


def test_a_screen_without_a_terminal_ends_as_before(
    host: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _screened() == 0

    out, err = capsys.readouterr()
    assert err == '' and 'console' not in out and 'compare' not in out


def test_a_screen_without_a_verdict_has_nothing_to_compare(
    host: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _at_a_terminal(monkeypatch)
    none = ScreenAttempt(trace_id='t1', score=None, passed=None, reason='provider_error')
    monkeypatch.setattr('deepgym.screen_runner.make_runner', lambda *_, **__: lambda *_: none)

    assert _screened() == 2

    assert _RUNS not in capsys.readouterr().err


@pytest.mark.parametrize('terminal', [True, False], ids=['terminal', 'file'])
@pytest.mark.parametrize(
    ('names', 'what'), [(['a'], 'it'), (['a', 'b'], 'them')], ids=['one', 'two']
)
@pytest.mark.usefixtures('registry_cache')
def test_register_says_at_a_terminal_where_the_gym_is_seen(
    names: list[str],
    what: str,
    terminal: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    folders = _new_gyms(tmp_path, *names)
    capsys.readouterr()
    if terminal:
        _at_a_terminal(monkeypatch)

    assert _cli('register', *folders) == 0

    out, err = capsys.readouterr()
    assert out == ''.join(f'Registered local/{name}\n' for name in names)
    assert err == (f'To see {what} in the DeepGym UI: deepgym console\n' if terminal else '')
