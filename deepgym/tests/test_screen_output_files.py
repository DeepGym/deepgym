"""``deepgym screen`` replaces no file, and says how to give it another. It leaves none without an
attempt in it."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path

import pytest

from deepgym import DeepGym, cli_screen, screen_runner, screen_start
from deepgym.cli import _build_parser
from deepgym.models import Environment
from deepgym.screen import ScreenAttempt
from deepgym.screen_start import StartState

pytestmark = pytest.mark.usefixtures('keys')


@pytest.fixture(autouse=True)
def _in_a_folder_of_its_own(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)


def _screen(*tasks: str, start_states: bool = False) -> None:
    """Two attempts on each of *tasks*, one after the other."""
    options = ['--mode', 'local', '--allow-local-exec', '--keep', 'keep.txt']
    options += [] if start_states else ['--skip-start-state']
    command = ['screen', *tasks, '--model', 'm', '--attempts', '2', '--concurrency', '1', *options]
    cli_screen.run(_build_parser().parse_args(command))


def _solved(env: Environment, _: str, number: int) -> ScreenAttempt:
    return ScreenAttempt(trace_id=f'{env.name}-{number}', score=1.0, passed=True)


def _attempts_are(monkeypatch: pytest.MonkeyPatch, attempt: Callable[..., ScreenAttempt]) -> None:
    monkeypatch.setattr(screen_runner, 'make_runner', lambda *_, **__: attempt)


@pytest.mark.parametrize(('option', 'name'), [('--out', 'screen.jsonl'), ('--keep', 'keep.txt')])
def test_a_file_that_is_there_stays_and_the_option_for_another_is_named(
    monkeypatch: pytest.MonkeyPatch, option: str, name: str
) -> None:
    monkeypatch.setattr('deepgym.DeepGym', None)  # Nothing may start.
    Path(name).write_text('of an earlier screen')

    said = f'^Output already exists: {name}. Name another file with {option}$'
    with pytest.raises(FileExistsError, match=said):
        _screen('fizzbuzz')

    assert Path(name).read_text() == 'of an earlier screen'


def test_a_file_that_comes_meanwhile_stays(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two screens begin at once, say."""

    def start(mode: str) -> DeepGym:
        Path('screen.jsonl').write_text('of another screen')
        return DeepGym(mode=mode)

    monkeypatch.setattr('deepgym.DeepGym', start)

    with pytest.raises(FileExistsError):
        _screen('fizzbuzz')

    assert Path('screen.jsonl').read_text() == 'of another screen'


@pytest.mark.parametrize('removed', [False, True], ids=['there', 'removed meanwhile'])
@pytest.mark.parametrize('error', [KeyboardInterrupt(), ValueError('It broke')], ids=repr)
def test_a_screen_that_ends_before_its_first_task_has_leaves_none_and_can_start_again(
    error: BaseException, removed: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    def attempt(env: Environment, model: str, number: int) -> ScreenAttempt:
        if number == 1:
            return _solved(env, model, number)
        if removed:
            Path('screen.jsonl').unlink()
        raise error

    _attempts_are(monkeypatch, attempt)
    with pytest.raises(type(error)):
        _screen('fizzbuzz')
    assert not [*Path().glob('*.jsonl'), *Path().glob('*.txt')]

    _attempts_are(monkeypatch, _solved)
    _screen('fizzbuzz')
    assert len(Path('screen.jsonl').read_text().splitlines()) == 3


@pytest.mark.parametrize('finished', [(), ('fizzbuzz',)], ids=['alone', 'after a finished task'])
def test_a_row_without_an_attempt_neither_keeps_nor_costs_a_file(
    finished: tuple[str, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The start state of two_sum stops it. Ctrl-C comes in reverse_string."""

    def graded(_: DeepGym, env: Environment) -> StartState:
        why = 'It is solved' if env.name == 'two_sum' else None
        return StartState(score=None, passed=None, error_type=None, details='', stopped=why)

    def attempt(env: Environment, model: str, number: int) -> ScreenAttempt:
        assert '"task_id": "two_sum"' in Path('screen.jsonl').read_text()
        if env.name in finished:
            return _solved(env, model, number)
        raise KeyboardInterrupt

    monkeypatch.setattr(screen_start, 'grade_start_state', graded)
    _attempts_are(monkeypatch, attempt)
    with pytest.raises(KeyboardInterrupt):
        _screen(*finished, 'two_sum', 'reverse_string', start_states=True)

    assert Path('screen.jsonl').exists() == Path('keep.txt').exists() == bool(finished)


@pytest.mark.parametrize('link', [False, True], ids=['a file', 'a link'])
def test_what_has_its_name_by_then_stays(link: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Somebody moves the report of a screen that hangs, starts a second one and ends the first."""
    report = Path('screen.jsonl')

    def attempt(env: Environment, model: str, number: int) -> ScreenAttempt:
        if number == 1:  # The last one moves it, as another could still begin after that.
            return _solved(env, model, number)
        report.rename('moved')
        if link:
            report.symlink_to('moved')
        else:
            report.write_text('of another screen')
        raise KeyboardInterrupt

    _attempts_are(monkeypatch, attempt)
    with pytest.raises(KeyboardInterrupt):
        _screen('fizzbuzz')

    assert report.is_symlink() if link else report.read_text() == 'of another screen'


def test_a_file_that_gets_its_number_with_its_first_line_goes_too(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """As on exFAT, which many USB drives have."""
    numbered = os.fstat

    def late(file: int) -> os.stat_result:
        found = numbered(file)
        return found if found.st_size else os.stat_result((found.st_mode, 0, *found[2:]))

    def attempt(*_: object) -> ScreenAttempt:
        raise KeyboardInterrupt

    monkeypatch.setattr(os, 'fstat', late)
    _attempts_are(monkeypatch, attempt)
    with pytest.raises(KeyboardInterrupt):
        _screen('fizzbuzz')

    assert not Path('screen.jsonl').exists()


def test_a_folder_that_lets_nothing_go_does_not_hide_why_it_ended(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(*_: object, **__: object) -> None:
        raise PermissionError('This folder keeps its files')

    def attempt(*_: object) -> ScreenAttempt:
        raise ValueError('It broke')

    monkeypatch.setattr(Path, 'unlink', refuse)
    _attempts_are(monkeypatch, attempt)
    with pytest.raises(ValueError, match='^It broke$'):
        _screen('fizzbuzz')


def test_ctrl_c_right_after_its_first_row_keeps_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """Here none of its attempts has a verdict. The row says why."""

    def failed(_: Environment, __: str, number: int) -> ScreenAttempt:
        return ScreenAttempt(trace_id=f'{number}', score=None, passed=None, reason='provider_error')

    def printed(*values: object, **options: object) -> None:
        print(*values, **options)
        if '"type": "task"' in str(values[0]):
            raise KeyboardInterrupt

    monkeypatch.setattr(cli_screen, 'print', printed, raising=False)
    _attempts_are(monkeypatch, failed)
    with pytest.raises(KeyboardInterrupt):
        _screen('fizzbuzz')

    assert len(Path('screen.jsonl').read_text().splitlines()) == 2


def test_one_that_ends_after_it_keeps_what_it_has(monkeypatch: pytest.MonkeyPatch) -> None:
    def attempt(env: Environment, model: str, number: int) -> ScreenAttempt:
        if env.name == 'fizzbuzz':
            return _solved(env, model, number)
        raise KeyboardInterrupt

    _attempts_are(monkeypatch, attempt)
    with pytest.raises(KeyboardInterrupt):
        _screen('fizzbuzz', 'reverse_string')

    _, row = map(json.loads, Path('screen.jsonl').read_text().splitlines())
    assert (row['task_id'], row['valid']) == ('fizzbuzz', 2)
    assert Path('keep.txt').read_text() == ''
