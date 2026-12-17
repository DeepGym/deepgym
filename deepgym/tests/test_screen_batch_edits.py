"""A screen refuses a task whose files change while its attempts run, before paying for more.

A task loaded from a folder reads its verifier from disk each time it runs. The attempts
here call no model.
"""

from pathlib import Path

import pytest

from deepgym import screen_batch as screen_batch_module
from deepgym.models import Environment
from deepgym.screen import ScreenAttempt
from deepgym.screen_batch import GradeStart, Spend, screen_batch
from deepgym.screen_start import StartState
from deepgym.traces.schema import environment_sha256


def screen(
    env: Environment,
    manifest: str,
    calls: list[object],
    edit: Path | None,
    grade_start: GradeStart | None = None,
) -> None:
    """Screen *env*, not gated, one attempt at a time; each attempt may edit a file."""

    def attempt(env: Environment, model: str, number: int) -> ScreenAttempt:
        calls.append(number)
        if edit is not None:
            edit.write_text('return 0.0')  # the attempt may already run with the edit
        return ScreenAttempt(trace_id=str(number), score=1.0, passed=True)

    screen_batch(
        {'a': env},
        attempt,
        lambda row: None,
        spend=Spend(),
        concurrency=1,
        manifest={'a': manifest},
        model='m',
        attempts=3,
        min_valid=1,
        gate=False,
        second_model=None,
        grade_start=grade_start,
    )


@pytest.fixture
def verifier(tmp_path: Path) -> Path:
    path = tmp_path / 'verifier.py'
    path.write_text('return 1.0')
    return path


def test_a_task_edited_during_an_attempt_stops_the_screen_when_it_ends(verifier: Path) -> None:
    env = Environment(task='a', verifier_path=verifier)
    calls: list[object] = []

    with pytest.raises(ValueError, match='a: task changed after the screen was planned'):
        screen(env, environment_sha256(env), calls, edit=verifier)

    assert calls == [1]  # not once every attempt has run and been paid for


def test_each_attempt_is_checked_before_it_starts_and_after_it_ends(
    verifier: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = Environment(task='a', verifier_path=verifier)
    events: list[object] = []
    monkeypatch.setattr(screen_batch_module, 'check_unchanged', lambda *_: events.append('check'))

    screen(env, environment_sha256(env), events, edit=None)

    # The check after the last attempt catches an edit no later attempt would see, and one
    # undone before the next attempt starts.
    assert events == [event for number in (1, 2, 3) for event in ('check', number, 'check')]


def test_a_start_state_is_checked_before_it_is_graded_and_after(
    verifier: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = Environment(task='a', verifier_path=verifier)
    events: list[object] = []
    monkeypatch.setattr(screen_batch_module, 'check_unchanged', lambda *_: events.append('check'))

    def grade(task: Environment) -> StartState:
        events.append('start state')
        return StartState(score=0.0, passed=False, error_type=None, details='', stopped=None)

    screen(env, environment_sha256(env), events, edit=None, grade_start=grade)

    attempts = [event for number in (1, 2, 3) for event in ('check', number, 'check')]
    assert events == ['check', 'start state', 'check', *attempts]


def test_a_task_edited_after_planning_runs_no_attempt(verifier: Path) -> None:
    env = Environment(task='a', verifier_path=verifier)
    planned = environment_sha256(env)
    verifier.write_text('return 0.0')
    calls: list[object] = []

    with pytest.raises(ValueError, match='a: task changed after the screen was planned'):
        screen(env, planned, calls, edit=None)

    assert calls == []
