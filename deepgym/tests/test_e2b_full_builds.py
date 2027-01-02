"""An E2B account that builds only so many images at once: which build waits, and for how long."""

from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from types import SimpleNamespace

import pytest

from deepgym.exceptions import SandboxUnreachableError, is_infrastructure_failure
from deepgym.sandboxes import open_now, places
from deepgym.sandboxes.build_log import UNREAD
from tests.e2b_account import until
from tests.e2b_builds_support import (  # noqa: F401
    E2B,
    build,
    e2b_that_builds,
    in_line,
    stopped_clock,
    stub_registry,
)
from tests.e2b_image_support import Template
from tests.left_threads import begun


def test_every_new_image_gets_its_turn(e2b: E2B, caplog: pytest.LogCaptureFixture) -> None:
    with ThreadPoolExecutor(6) as pool:
        names = pool.map(build, [f'task-{number}' for number in range(12)])
        for left in range(12, 0, -1):
            until(lambda left=left: len(e2b.running) == min(2, left))
            e2b.end()
            until(lambda left=left: len(Template.builds) == 13 - left)

    assert len(set(names)) == len(Template.builds) == 12
    (said,) = [record.getMessage() for record in caplog.records]
    assert said.startswith('The E2B account is full: it builds at most 2 images at once. DeepGym ')


def test_one_build_asks_for_each_place_that_gets_free(e2b: E2B) -> None:
    e2b.places = 1
    runs = [begun(lambda number=number: build(f'task-{number}')) for number in range(3)]
    until(lambda: e2b.running)
    in_line(2)
    refused = len(e2b.asked) - 1

    for ended in range(1, 4):
        e2b.end()
        until(lambda ended=ended: len(Template.builds) == ended and len(e2b.running) == (ended < 3))
        time.sleep(0.05)
        assert len(e2b.asked) - refused == min(ended + 1, 3)

    assert all(run.result(30) for run in runs)


def test_a_build_waits_while_one_of_this_process_runs(e2b: E2B, clock: SimpleNamespace) -> None:
    """If E2B then doesn't start it, it waits once more."""
    e2b.places = e2b.late_refusals = 1
    first = begun(lambda: build('one'))
    until(lambda: not e2b.late_refusals)
    in_line(1)
    clock.now += 1
    until(lambda: e2b.running)
    second = begun(lambda: build('two'))
    in_line(1)
    clock.now += 3500
    time.sleep(0.1)
    in_line(1)

    e2b.late_refusals = 1
    e2b.end()
    assert first.result(30)
    until(lambda: not e2b.late_refusals)
    in_line(1)
    time.sleep(0.1)
    assert not second.done()

    clock.now += 1
    e2b.end()
    assert second.result(30)


def test_a_build_that_e2b_does_not_start_comes_next_again(
    e2b: E2B, clock: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """E2B counts it until the same image is asked for again, so nobody else gets that place."""
    monkeypatch.setattr(places, '_FULL_S', 3)
    e2b.places, runs = 1, [begun(partial(build, 'one'))]
    until(lambda: e2b.running)
    for waiting, image in enumerate(('two', 'three'), 1):
        clock.now += 1
        runs.append(begun(partial(build, image)))
        in_line(waiting)

    def one_runs_as_time_passes() -> bool:
        clock.now += 0.1
        return bool(e2b.running)

    e2b.late_refusals = 1
    e2b.end()
    until(lambda: not e2b.late_refusals)
    for _ in range(2):
        until(one_runs_as_time_passes)
        e2b.end()

    assert all(run.result(30) for run in runs)


def test_nobody_waits_for_ever_for_builds_that_e2b_never_starts(
    e2b: E2B, clock: SimpleNamespace
) -> None:
    """Those who waited for the first of them don't wait as long once more."""
    e2b.late_refusals = 10_000
    runs = [begun(partial(build, image)) for image in ('one', 'one', 'two')]
    until(lambda: len(e2b.came) == 3)

    def all_end_as_time_passes() -> bool:
        clock.now += 1
        return all(run.done() for run in runs)

    until(all_end_as_time_passes)

    assert 1600 <= clock.now < 1700
    assert all('No place got free in 10 minutes' in str(run.exception(0)) for run in runs)


def test_who_waits_for_an_image_waits_ten_minutes_in_all(e2b: E2B, clock: SimpleNamespace) -> None:
    """The one that asks for it, and then those who waited for that one."""
    e2b.places = 0
    runs = [begun(build) for _ in range(3)]
    until(lambda: len(e2b.came) == 3)
    in_line(1)
    clock.now += 599
    time.sleep(0.1)
    in_line(1)

    clock.now += 1

    for run in runs:
        failed = run.exception(30)
        assert isinstance(failed, SandboxUnreachableError) and is_infrastructure_failure(failed)
        assert 'template builds (0)' in str(failed) and 'No place got free in 10' in str(failed)


@pytest.mark.parametrize(
    ('kind', 'why'), [('BuildException', UNREAD), ('RateLimitException', '429: Rate limit')]
)
def test_the_second_build_of_an_image_waits_ten_minutes_of_its_own(
    e2b: E2B, clock: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, kind: str, why: str
) -> None:
    """After one that E2B ended, and after a refusal in the middle of one."""
    from deepgym.sandboxes.e2b import images

    def that_of_another_process(name: str, unstarted_s: float = 0) -> tuple[None, None]:
        clock.now += 3000
        return None, None

    monkeypatch.setattr(images, 'state_after', that_of_another_process)
    run = begun(build)
    until(lambda: e2b.running)
    clock.now += 3000
    e2b.places = 0
    e2b.end(getattr(sys.modules['e2b'], kind)(why))
    in_line(1)
    clock.now += 599
    time.sleep(0.1)
    in_line(1)

    clock.now += 1

    assert 'No place got free in 10 minutes' in str(run.exception(30))


def test_ctrl_c_ends_the_wait_of_all(e2b: E2B, monkeypatch: pytest.MonkeyPatch) -> None:
    e2b.places = 0
    runs = [begun(build) for _ in range(3)]
    until(lambda: len(e2b.came) == 3)
    in_line(1)

    monkeypatch.setattr(open_now, '_refused', True)

    assert {str(run.exception(30)) for run in runs} == {'The command was interrupted'}
    assert len(e2b.asked) == 1
    in_line(0)


@pytest.mark.parametrize('late', [0, 1])
def test_a_log_has_only_the_builds_that_e2b_had_a_place_for(e2b: E2B, late: int) -> None:
    from deepgym.sandboxes.e2b.images import record_builds

    e2b.places, logs = 1, []

    def recorded() -> str:
        with record_builds([], [], logs):
            return build('two')

    first = begun(lambda: build('one'))
    until(lambda: e2b.running)
    second = begun(recorded)
    in_line(1)
    e2b.late_refusals = late
    e2b.end()
    assert first.result(30)
    e2b.end()

    name = second.result(30)
    assert [line.split(': ')[0] for line in logs] == [
        'Requesting build for template',
        'Template created with ID',
    ] * (1 + late)
    assert e2b.asked.count(name) == 2 + late
