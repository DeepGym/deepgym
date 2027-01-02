"""Processes that need the same new template at once. E2B goes on with one of their builds, not
always the newest, and ends the others, so all of them use that one."""

from __future__ import annotations

import sys
from collections.abc import Callable
from types import SimpleNamespace

import pytest

from deepgym.exceptions import SandboxError
from deepgym.sandboxes.availability import UPDATE_E2B
from deepgym.sandboxes.build_log import UNREAD
from tests.e2b_image_support import Template, stub_registry  # noqa: F401


class _E2B:
    """E2B, as one of these processes sees it. *phases* holds the template's builds at the start and
    after each of ours, the newest first: whose each is ('ours', 'other', or 'old' for one from
    before), then its states, one a second, of which the last stays. Without one of ours E2B refused
    it, and the template of a 'gone' one was deleted."""

    def __init__(self, phases: list[str]) -> None:
        self._phases = [
            [build.split() for build in phase.split(',')] if phase else [] for phase in phases
        ]
        self.now = self.builds = self._second = 0
        self.shared: str | None = None
        """The name that every process asks for, which comes first."""
        self.answer = 'what E2B says'

    def _states(self) -> dict[str, str]:
        found = {}
        for number, (whose, *states) in enumerate(self._phases[self.builds]):
            build = whose if whose == 'old' else f'{whose}-{self.builds}{number}'
            found[build] = states[min(self._second, len(states) - 1)]
        return found

    def sleep(self, seconds: float) -> None:
        self.now += seconds
        self._second += 1
        assert self.now < 9999, 'waits for ever'

    def exists(self, name: str) -> bool:
        self.shared = self.shared or name
        return 'gone' not in (self._states().values() or ['gone'])

    def list_builds(
        self, name: str, *, statuses: list[str] | None = None, limit: int = 100
    ) -> SimpleNamespace:
        assert self.exists(name), 'the SDK raises'
        builds = [
            SimpleNamespace(build_id=build, status=state)
            for build, state in self._states().items()
            if statuses is None or state in statuses
        ]
        return SimpleNamespace(next_items=lambda: builds[:limit])

    def build(self, template: Template, name: str, **options: object) -> None:
        self.builds += 1
        self._second = 0
        ours = {build: state for build, state in self._states().items() if build[:4] == 'ours'}
        for build in ours:
            options['on_build_logs'](SimpleNamespace(message=f'Build ID: {build}'))
        if 'ready' not in ours.values():
            raise sys.modules['e2b'].BuildException(self.answer)


@pytest.fixture
def e2b(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, registry: object) -> _E2B:
    from deepgym.sandboxes.e2b import builds

    e2b = _E2B(request.param)
    clock = SimpleNamespace(monotonic=lambda: e2b.now, sleep=e2b.sleep)
    monkeypatch.setattr(builds, 'time', clock)
    for name in ('exists', 'list_builds', 'build'):
        monkeypatch.setattr(Template, name, getattr(e2b, name), raising=False)
    return e2b


@pytest.mark.parametrize(
    ('e2b', 'builds', 'seconds'),
    [
        pytest.param(['other building building ready'], 0, 2, id='under way'),
        pytest.param(['other error, other building ready'], 0, 1, id='under way, not the newest'),
        pytest.param(['other building, old ready'], 0, 0, id='ready, and built again'),
        pytest.param(['other building error', 'ours ready'], 1, 1, id='under way, fails'),
        pytest.param(['other building gone', 'ours ready'], 1, 1, id='under way, deleted'),
        pytest.param(['old waiting', 'ours ready'], 1, 0, id='left before its start'),
        pytest.param(['', 'other waiting building ready, ours error'], 1, 2, id='newer'),
        pytest.param(['', 'other ready, ours error'], 1, 0, id='newer, ready already'),
        pytest.param(['', 'other building ready'], 1, 1, id='ours refused'),
        pytest.param(['', 'ours error, other waiting building ready'], 1, 2, id='older'),
        pytest.param(['', 'ours error, other ready'], 1, 0, id='older, ready already'),
        pytest.param(
            ['', 'other error, ours error, other building ready'], 1, 1, id='older, and one newer'
        ),
        pytest.param(['old waiting', 'old waiting building ready'], 1, 2, id='from before'),
        pytest.param(['', 'other building error, ours error', 'ours ready'], 2, 1, id='it fails'),
        pytest.param(['', 'other error, ours error', 'ours ready'], 2, 0, id='failed already'),
        pytest.param(['', 'other waiting, ours error', 'ours ready'], 2, 300, id='never starts'),
        pytest.param(['', 'other building, ours error', 'ours ready'], 2, 3600, id='never ends'),
        pytest.param(
            ['', 'other waiting, ours error, old building', 'ours ready'], 2, 3600, id='both'
        ),
        pytest.param(
            ['', 'other building error, ours error', 'ours error, other ready'], 2, 1, id='twice'
        ),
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
        pytest.param(
            ['old waiting', 'ours error, old error'],
            1,
            'what E2B says',
            id='it failed, one left before',
        ),
        pytest.param(['', ''], 1, 'what E2B says', id='refused'),
        pytest.param(['old error', 'old error'], 1, 'what E2B says', id='refused, one before'),
        pytest.param(['old error', 'ours gone'], 1, 'what E2B says', id='its template was deleted'),
        pytest.param(
            ['', 'other error, ours error', 'other error, ours error'],
            2,
            'that did not get ready either: what E2B says',
            id='newer ones failed too',
        ),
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


@pytest.mark.parametrize(
    'e2b', [['', *['ours error, other building error'] * 2]], ids=['twice'], indirect=True
)
@pytest.mark.parametrize(
    ('log', 'why'),
    [
        (['exit status 3'], 'exit status 3'),
        ([], 'Build failed'),
        ([UNREAD], f'{UNREAD}\nE2B fails this build because it .* let it print nothing: .*'),
    ],
)
def test_the_error_says_why_the_other_build_failed(e2b: _E2B, log: list[str], why: str) -> None:
    from deepgym.sandboxes.e2b.builds import failures
    from deepgym.sandboxes.e2b.images import image_template

    Template.log = log
    said = f': ended for one of another process, that did not get ready either: {why}$'
    with pytest.raises(SandboxError, match=said) as failed:
        image_template('python:stable')
    assert e2b.builds == 2
    noted = [str(each) for of_one in failures.values() for each in of_one]
    assert str(failed.value) in noted, 'for who waited in this process'


@pytest.mark.parametrize(
    'e2b',
    [['', 'other building error, ours error', 'ours error']],
    ids=['ended once'],
    indirect=True,
)
def test_the_error_has_the_log_of_its_own_build(e2b: _E2B, monkeypatch: pytest.MonkeyPatch) -> None:
    from deepgym.sandboxes.e2b.images import image_template

    def build(template: Template, name: str, *, on_build_logs: Callable, **options: object) -> None:
        for said in ('RUN make', f'[stdout]: number {e2b.builds + 1}'):
            on_build_logs(SimpleNamespace(message=f'[builder 1/1] {said}'))
        on_build_logs(SimpleNamespace(message='Build failed: what E2B says'))
        e2b.build(template, name, on_build_logs=on_build_logs, **options)

    monkeypatch.setattr(Template, 'build', build)
    with pytest.raises(SandboxError) as failed:
        image_template('python:stable')
    assert str(failed.value).splitlines()[1:] == [
        'The command: RUN make',
        'The end of the build log:',
        '> number 2',
    ]


@pytest.mark.parametrize('e2b', [['other building', 'other building']], indirect=True)
@pytest.mark.parametrize(
    ('answer', 'shared'),
    [
        ('The build was canceled because it was superseded by a newer one.', True),
        ('400: build is not in waiting state', True),
        ("403: Alias 'deepgym-a' already used", True),
        ('409: Build is no longer pending', True),
        ("500: Error when inserting alias 'deepgym-a': ERROR: duplicate key value violates", True),
        ('exit status 3', False),
    ],
)
def test_an_sdk_that_cannot_tell_does_not_wait(
    e2b: _E2B, monkeypatch: pytest.MonkeyPatch, answer: str, shared: bool
) -> None:
    """The error says what to do if the build ended for one of another process."""
    from deepgym.sandboxes.e2b.images import image_template

    e2b.answer = answer
    monkeypatch.delattr(Template, 'list_builds')
    with pytest.raises(SandboxError) as failed:
        image_template('python:stable')
    said, *below = str(failed.value).splitlines()
    assert said.endswith(f': {answer}') and (e2b.builds, e2b.now) == (1, 0)
    assert len(below) == shared and all(UPDATE_E2B in line for line in below)


@pytest.mark.parametrize('e2b', [['', 'ours error']], indirect=True)
def test_an_sdk_that_can_tell_needs_no_update(e2b: _E2B) -> None:
    from deepgym.sandboxes.e2b.images import image_template

    e2b.answer = '400: build is not in waiting state'
    with pytest.raises(SandboxError, match=f'{e2b.answer}$'):
        image_template('python:stable')


@pytest.mark.parametrize('e2b', [['other building', 'ours ready']], indirect=True)
def test_a_recorded_build_never_waits(e2b: _E2B) -> None:
    from deepgym.sandboxes.e2b.images import image_template, record_builds

    built, kept, logs = [], [], []
    with record_builds(built, kept, logs):
        name = image_template('python:stable')[0]
    assert (built, kept, logs) == ([name], [], ['Build ID: ours-10'])
    assert (e2b.builds, e2b.now) == (1, 0) and name != e2b.shared
