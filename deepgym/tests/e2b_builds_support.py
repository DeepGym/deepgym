"""An E2B account that builds only so many images at once, and what tests do with it."""

from __future__ import annotations

import sys
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from types import SimpleNamespace

import pytest

from deepgym.sandboxes import places
from tests.e2b_account import until
from tests.e2b_image_support import Registry, Template, stub_registry  # noqa: F401


class E2B:
    """E2B, which builds two images at once. Each build goes on until the test ends it."""

    def __init__(self, sdk: SimpleNamespace) -> None:
        self._sdk = sdk
        self._lock = threading.Lock()
        self.places = 2
        self.late_refusals = 0
        """How many builds E2B refuses to start once it has a place and an id for them."""
        self._unstarted: set[str] = set()
        """Their templates. Each has its place until E2B is asked for the same one again."""
        self.printed: list[str] = []
        """What the steps of each build print."""
        self.running: dict[str, Future] = {}
        """The builds that go on, by the name of their template."""
        self.asked: list[str] = []
        """What E2B was asked to build, each time, also if it refused that."""
        self.came: list[str] = []
        """The template of each run, from when the run counts among those that wait for it."""

    def build(
        self, template: Template, name: str, *, on_build_logs: Callable, **size: object
    ) -> None:
        on_build_logs(SimpleNamespace(message=f'Requesting build for template: {name}'))
        with self._lock:
            self.asked.append(name)
            if len(self.running) + len(self._unstarted - {name}) >= self.places:
                raise self._sdk.RateLimitException(
                    '429: Rate limit exceeded, please try again later. - you have reached the '
                    f'maximum number of concurrent template builds ({self.places}). Please wait'
                )
            self._unstarted.discard(name)
            late, self.late_refusals = self.late_refusals > 0, max(self.late_refusals - 1, 0)
            if late:
                self._unstarted.add(name)
            else:
                ends = self.running[name] = Future()
        for line in (f'Template created with ID: id-of-{name}, Build ID: {name}', *self.printed):
            on_build_logs(SimpleNamespace(message=line))
        if late:
            raise self._sdk.RateLimitException('429: Rate limit exceeded, please try again')
        try:
            ends.result(30)
        finally:
            del self.running[name]
        Template.builds[name] = template

    def end(self, failure: Exception | None = None) -> None:
        """End the oldest build that goes on, once there is one, and wait until it is gone."""
        until(lambda: self.running)
        name, ends = next(iter(self.running.items()))
        ends.set_exception(failure) if failure else ends.set_result(None)
        until(lambda: self.running.get(name) is not ends)


@pytest.fixture(name='e2b')
def e2b_that_builds(
    registry: Registry,  # noqa: F811 - the fixture imported above
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[E2B]:
    from deepgym.sandboxes.e2b import builds, images

    sdk = sys.modules['e2b']
    monkeypatch.setattr(sdk, 'SandboxException', type('SandboxException', (Exception,), {}))
    refusal = type('RateLimitException', (sdk.SandboxException,), {'status_code': 429})
    monkeypatch.setattr(sdk, 'RateLimitException', refusal, raising=False)
    monkeypatch.setattr(images, 'resolve_image', lambda image: (f'{image}@{image}', '/', None))
    monkeypatch.setattr(images, 'image_env', lambda image: ())
    monkeypatch.setattr(places, 'LOOKS_UP_S', 0.01)
    monkeypatch.setattr(places, '_FULL_S', 1000)  # Nobody asks just because time has passed.
    monkeypatch.setattr(places, '_RATE_S', 0.01)
    e2b, lock = E2B(sdk), images._build_lock
    monkeypatch.setattr(images, '_build_lock', lambda name: e2b.came.append(name) or lock(name))
    monkeypatch.setattr(Template, 'build', e2b.build)

    def forget() -> None:
        builds.failures.clear()
        images.E2B_BUILDS._start_over()

    forget()
    yield e2b
    forget()


@pytest.fixture(name='clock')
def stopped_clock(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    from deepgym.sandboxes.e2b import images

    clock = SimpleNamespace(now=1000.0, monotonic=lambda: clock.now)
    monkeypatch.setattr(places, 'time', clock)
    monkeypatch.setattr(images, 'time', clock)
    return clock


def build(image: str = 'task') -> str:
    """Have the template of *image* ready, and return its name."""
    from deepgym.sandboxes.e2b.images import image_template

    return image_template(image)[0]


def in_line(count: int) -> None:
    """Wait until so many builds stand there, and nobody asks."""
    from deepgym.sandboxes.e2b.images import E2B_BUILDS

    until(lambda: [turn.asks for turn in E2B_BUILDS._line] == [False] * count)
