"""A Harbor run whose grader's sandbox is late, or slow to go, at OpenRLHF's endpoint."""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from deepgym import DeepGym, answer_clock
from deepgym.harbor import HarborEnvironment
from deepgym.integrations import openrlhf
from tests.test_harbor import HELLO
from tests.test_harbor_isolation import _ENCODED, _IDS, _PASS, _PROBE, _RUN_TESTS
from tests.test_harbor_snapshot import Service, _task, snapshot_service  # noqa: F401
from tests.test_openrlhf_deadline import _graded
from tests.test_sandboxes import FakeSandbox, e2b_program


class Graders:
    """Opens each run's agent sandbox with *create*, and its grader's as *hangs* says: something of
    it takes until the test is over, or for a moment: until a plain one is asked for beside it.
    That one takes *plain_s*, or is refused."""

    def __init__(
        self, create: Callable[..., object], hangs: str, plain_s: float | None = 0
    ) -> None:
        self.over, self.opened, self.compared = threading.Event(), 0, 0
        self._asked = threading.Event()
        self._create, self._hangs, self._plain_s = create, hangs, plain_s

    def _hang(self, *args: object, **options: object) -> None:
        self.over.wait(30)
        raise ConnectionResetError('the test is over')

    def works(self) -> bool:
        self.compared += 1
        self._asked.set()
        return self._plain_s is not None and not self.over.wait(self._plain_s)

    def open(self, *args: object, **options: object) -> object:
        self.opened += 1
        if self.opened == 1:
            self.over.wait(1.5 if 'after a late start' in self._hangs else 0)
            return self._create(*args, **options)
        if self._hangs == 'its creation':
            self._hang()
        if self._hangs == 'its creation, asked again and again':
            over = self.over.wait(0.3)
            raise ConnectionError('the test is over' if over else '504: Failed to place sandbox')
        if 'after a slow creation' in self._hangs:
            self.over.wait(1.5)
        if 'for a moment' in self._hangs:
            self._asked.wait(30)
        box = self._create(*args, **options)
        if commands := getattr(box, 'commands', None):
            run = commands.run

            def ran(script: str, **asked: object) -> object:
                started = run(script, **asked)
                tests = 'tests' in self._hangs and _RUN_TESTS in e2b_program(script)
                if self._hangs == 'its boot' or tests:
                    started.wait = self._hang
                return started

            commands.run = ran
        if self._hangs == 'its deletion':
            box.kill = self._hang
        return box


@pytest.fixture
def graders(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., Graders]]:
    """Makes the graders of a test. A request waits 3 s, of which an answer may lose 1 s."""
    monkeypatch.setattr(answer_clock, 'SLOW_S', 1.0)
    monkeypatch.setattr(openrlhf, '_REQUEST_BUDGET_S', 3.0)
    made: list[Graders] = []

    def make(*how: object) -> Graders:
        made.append(Graders(*how))
        return made[-1]

    yield make
    for each in made:
        each.over.set()


@pytest.mark.parametrize(
    ('hangs', 'plain_s', 'why'),
    [
        ('its creation', 0, True),
        ('its creation', 1.5, False),
        ('its creation', 30, False),
        ('its creation', None, False),
        ('its boot', 0, True),
        ('its tests', 0, True),
        ('its tests after a slow creation', 0, True),
        ('its tests after a slow creation', 30, False),
        ('its tests after a late start', 0, False),
    ],
)
def test_a_grader_that_boots_from_the_agents_machine(
    tmp_path: Path,
    service: Service,
    monkeypatch: pytest.MonkeyPatch,
    graders: Callable[..., Graders],
    hangs: str,
    plain_s: float | None,
    why: bool,
) -> None:
    """Its creation is E2B's time only if a plain sandbox does not come in time either."""
    late = graders(service.create, hangs, plain_s)
    monkeypatch.setattr('e2b.Sandbox.create', late.open)
    monkeypatch.setattr('deepgym.sandboxes.e2b.sandbox._works', late.works)

    reward, error_type = _graded(DeepGym(mode='e2b'), _task(tmp_path), 'touch output')

    assert error_type == 'deadline_exceeded' and late.opened == 2
    assert late.compared == ('creation' in hangs)
    assert reward == 0 if why else math.isnan(reward)


@pytest.mark.parametrize(
    ('hangs', 'failure', 'graded'),
    [
        ('its creation for a moment', '', (1, None)),
        ('its deletion', '', (1, None)),
        ('its deletion', 'ownership', (0, 'policy_sandbox_failure')),
    ],
)
def test_a_run_that_is_graded_in_time_gets_its_score(
    tmp_path: Path,
    service: Service,
    monkeypatch: pytest.MonkeyPatch,
    graders: Callable[..., Graders],
    hangs: str,
    failure: str,
    graded: tuple[float, str | None],
) -> None:
    """However long its clean-up takes, and though its grader came a little late."""
    service.failure = failure
    late = graders(service.create, hangs)
    monkeypatch.setattr('e2b.Sandbox.create', late.open)
    monkeypatch.setattr('deepgym.sandboxes.e2b.sandbox._works', late.works)

    assert _graded(DeepGym(mode='e2b'), _task(tmp_path), 'touch output') == graded
    assert late.compared == ('creation' in hangs)


@pytest.mark.parametrize(
    ('hangs', 'why'), [('its creation', False), ('its boot', False), ('its tests', True)]
)
def test_a_fresh_grader_on_e2b(
    tmp_path: Path,
    service: Service,
    monkeypatch: pytest.MonkeyPatch,
    graders: Callable[..., Graders],
    hangs: str,
    why: bool,
) -> None:
    """Nothing of the agent's is in it before its files are, so no plain one is asked for."""
    service.agent.answers += [_ENCODED, _PASS]
    late = graders(service.create, hangs)
    monkeypatch.setattr('e2b.Sandbox.create', late.open)
    monkeypatch.setattr('deepgym.sandboxes.e2b.sandbox._works', late.works)

    env = _task(tmp_path, 'artifacts=["/app/hello.txt"]')
    reward, error_type = _graded(DeepGym(mode='e2b'), env, 'touch output')

    assert error_type == 'deadline_exceeded' and late.opened == 2 and not late.compared
    assert reward == 0 if why else math.isnan(reward)


@pytest.mark.parametrize(('plain_s', 'why'), [(0, True), (30, False)])
def test_a_grader_that_e2b_finds_no_place_for(
    tmp_path: Path,
    service: Service,
    monkeypatch: pytest.MonkeyPatch,
    graders: Callable[..., Graders],
    plain_s: float,
    why: bool,
) -> None:
    """One plain sandbox shows whose time it is, however often E2B is asked again."""
    late = graders(service.create, 'its creation, asked again and again', plain_s)
    monkeypatch.setattr('e2b.Sandbox.create', late.open)
    monkeypatch.setattr('deepgym.sandboxes.e2b.sandbox._works', late.works)
    monkeypatch.setattr('deepgym.sandboxes.e2b.sandbox.UNREACHABLE_S', 60)
    monkeypatch.setattr('deepgym.sandboxes.e2b.sandbox._AGAIN_S', 0)

    reward, error_type = _graded(DeepGym(mode='e2b'), _task(tmp_path), 'touch output')

    assert error_type == 'deadline_exceeded' and late.opened > 3 and late.compared == 1
    assert reward == 0 if why else math.isnan(reward)


def test_a_fresh_grader_of_another_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, graders: Callable[..., Graders]
) -> None:
    """Such as Docker, which may pull its image first."""
    answers = [('useradd', f'{_IDS}\n/app'), _PROBE, _ENCODED, _PASS]
    late = graders(lambda *args, **options: FakeSandbox(True, [*answers]), 'its creation')
    monkeypatch.setattr('deepgym.core.open_sandbox', late.open)
    monkeypatch.setattr('deepgym.core.check_provider', lambda provider: None)  # no daemon here

    env = HarborEnvironment.from_dir(HELLO).model_copy(update={'image': 'ubuntu:24.04'})
    reward, error_type = _graded(DeepGym(mode='docker'), env, 'touch output')

    assert error_type == 'deadline_exceeded' and late.opened == 2 and math.isnan(reward)
