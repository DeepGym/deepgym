"""Processes that need the same new template at once. E2B ends a build when a newer one of the same
name begins, so all of them use the newest."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from deepgym.exceptions import SandboxError
from tests.e2b_image_support import Template, stub_registry  # noqa: F401


class _E2B:
    """E2B, as one of these processes sees it. *newest* holds the newest build at the start and
    after each of ours: whose it is ('ours', 'other', 'first' for another's that has ours refused,
    or 'old' for one from before), then its states, one a second, of which the last stays. A
    'rebuilt' one has a ready one before it, and the template of a 'gone' one was deleted."""

    def __init__(self, newest: list[str]) -> None:
        self._newest = [build.split() for build in newest]
        self.now = self.builds = self._second = 0

    def _state(self) -> str:
        states = self._newest[self.builds][1:]
        return states[min(self._second, len(states) - 1)]

    def _id(self) -> str:
        whose = self._newest[self.builds][0]
        return whose if whose == 'old' else f'{whose}-{self.builds}'

    def sleep(self, seconds: float) -> None:
        self.now += seconds
        self._second += 1
        assert self.now < 9999, 'waits for ever'

    def exists(self, name: str) -> bool:
        return self._newest[self.builds] not in ([], ['ours', 'gone'])

    def list_builds(self, name: str, limit: int) -> SimpleNamespace:
        assert self.exists(name), 'the SDK raises'
        return SimpleNamespace(next_items=lambda: [SimpleNamespace(build_id=self._id())])

    def get_info(self, name: str) -> SimpleNamespace:
        ready = self._state() in ('ready', 'rebuilt') or None
        return SimpleNamespace(default_build=ready, build_status=self._state())

    def build(self, template: Template, name: str, **options: object) -> None:
        self.builds += 1
        self._second = 0
        if self._newest[self.builds][:1] in (['ours'], ['other']):  # else none was asked for
            options['on_build_logs'](SimpleNamespace(message=f'Build ID: ours-{self.builds}'))
        if self._newest[self.builds] != ['ours', 'ready']:
            raise sys.modules['e2b'].BuildException('what E2B says')


@pytest.fixture
def e2b(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, registry: object) -> _E2B:
    from deepgym.sandboxes.e2b import builds

    e2b = _E2B(request.param)
    clock = SimpleNamespace(monotonic=lambda: e2b.now, sleep=e2b.sleep)
    monkeypatch.setattr(builds, 'time', clock)
    for name in ('exists', 'list_builds', 'get_info', 'build'):
        monkeypatch.setattr(Template, name, getattr(e2b, name), raising=False)
    return e2b


@pytest.mark.parametrize(
    ('e2b', 'builds', 'seconds'),
    [
        pytest.param(['other building building ready'], 0, 2, id='under way'),
        pytest.param(['other rebuilt'], 0, 0, id='ready, and built again'),
        pytest.param(['other building error', 'ours ready'], 1, 1, id='under way, fails'),
        pytest.param(['old waiting', 'ours ready'], 1, 0, id='left before its start'),
        pytest.param(['', 'other waiting building ready'], 1, 2, id='newer'),
        pytest.param(['', 'other ready'], 1, 0, id='newer, ready already'),
        pytest.param(['', 'first building ready'], 1, 1, id='newer, and ours refused'),
        pytest.param(['', 'other building error', 'ours ready'], 2, 1, id='newer, fails'),
        pytest.param(['', 'other error', 'ours ready'], 2, 0, id='newer, failed already'),
        pytest.param(['', 'other waiting', 'ours ready'], 2, 300, id='newer, never starts'),
        pytest.param(['', 'other building', 'ours ready'], 2, 3600, id='newer, never ends'),
        pytest.param(['', 'other building error', 'other ready'], 2, 1, id='newer twice'),
    ],
    indirect=['e2b'],
)
def test_a_template_that_another_process_builds_is_used(
    e2b: _E2B, builds: int, seconds: int
) -> None:
    from deepgym.sandboxes.e2b.images import image_template

    assert image_template('python:stable')[0].startswith('deepgym-')
    assert (e2b.builds, e2b.now) == (builds, seconds)


@pytest.mark.parametrize(
    ('e2b', 'builds', 'said'),
    [
        pytest.param(['', 'ours error'], 1, 'what E2B says', id='it failed'),
        pytest.param(['', 'ours waiting'], 1, 'what E2B says', id='its files never arrived'),
        pytest.param(['', ''], 1, 'what E2B says', id='refused'),
        pytest.param(['old error', 'old error'], 1, 'what E2B says', id='refused, one before'),
        pytest.param(['', 'ours gone'], 1, 'what E2B says', id='its template was deleted'),
        pytest.param(['', 'other error', 'other error'], 2, 'not get ready either', id='newer'),
    ],
    indirect=['e2b'],
)
def test_a_build_of_our_own_that_failed_is_an_error_at_once(
    e2b: _E2B, builds: int, said: str
) -> None:
    from deepgym.sandboxes.e2b.images import image_template

    with pytest.raises(SandboxError, match=f'^E2B build requested default vCPU.*{said}'):
        image_template('python:stable')
    assert (e2b.builds, e2b.now) == (builds, 0)


@pytest.mark.parametrize('e2b', [['other building', 'other building']], indirect=True)
def test_an_sdk_that_cannot_tell_does_not_wait(e2b: _E2B, monkeypatch: pytest.MonkeyPatch) -> None:
    from deepgym.sandboxes.e2b.images import image_template

    monkeypatch.delattr(Template, 'get_info')
    monkeypatch.delattr(Template, 'list_builds')
    with pytest.raises(SandboxError, match='what E2B says'):
        image_template('python:stable')
    assert (e2b.builds, e2b.now) == (1, 0)


@pytest.mark.parametrize('e2b', [['other building', 'ours ready']], indirect=True)
def test_a_recorded_build_never_waits(e2b: _E2B) -> None:
    from deepgym.sandboxes.e2b.images import image_template, record_builds

    built, kept, logs = [], [], []
    with record_builds(built, kept, logs):
        name = image_template('python:stable')[0]
    assert (built, kept, logs) == ([name], [], ['Build ID: ours-1'])
    assert (e2b.builds, e2b.now) == (1, 0)
