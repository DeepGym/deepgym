"""A step of an E2B build that prints a character which E2B can't read. E2B fails the whole build
for it, even if every step works, with an error that names none. DeepGym builds once more then."""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from types import SimpleNamespace
from typing import NamedTuple

import pytest

from deepgym.exceptions import IncompatibleTaskError, SandboxError
from deepgym.sandboxes.image_steps import REFUSAL
from deepgym.sandboxes.protocol import SandboxResources
from tests.e2b_image_support import Registry, Template, stub_registry  # noqa: F401
from tests.test_e2b_build_log import OURS, _log, _numbered, _printed, _run

SAID = 'polling: grpc: error while marshaling: string field contains invalid UTF-8'
REQUESTED = f'E2B build requested {SandboxResources()}: '
ADVICE = (
    "\nE2B fails this build because it can't read a character that a step printed. If that is a "
    'command, let it print nothing: `RUN exec > /dev/null 2>&1 && make`, or '
    '`exec > /dev/null 2>&1` as the first line of a heredoc.'
)
AROUND = '\nThe text around it, with \ufffd for the character:'
AGAIN = (
    "E2B failed the build of python:stable because it can't read a character that a step printed. "
    'Building the image once more: the steps that are done print nothing then.'
)
MAKE = (_run('make'), *_printed('cc a.c', 'caf\ufffd'))
MADE = f'\nThe command: RUN make{AROUND}\n> caf\ufffd'


class _Build(NamedTuple):
    """How a build ends, what E2B has in its log then, and what the SDK reads of that meanwhile."""

    ends: str | type[BaseException] | None
    log: Sequence[str] = ()
    read: Sequence[str] | None = None


class _E2B:
    """E2B, whose *builds* end one after another."""

    builds: Sequence[_Build] = ()
    pages = 0
    """How often it was asked for a part of a log again."""

    def __init__(self) -> None:
        self.names: list[str] = []
        """What each build was asked to be called."""

    def build(
        self, template: Template, name: str, *, on_build_logs: Callable, **size: object
    ) -> None:
        ends, log, read = self.builds[len(self.names)]
        self.names.append(name)
        for line in (ids(len(self.names)), *(log if read is None else read)):
            on_build_logs(SimpleNamespace(message=line))
        if ends is not None:
            raise ends if isinstance(ends, type) else sys.modules['e2b'].BuildException(ends)
        Template.builds[name] = template

    def get_build_status(self, build: SimpleNamespace, *, logs_offset: int) -> SimpleNamespace:
        self.pages += 1
        assert build.template_id == 'one'
        log = self.builds[int(build.build_id) - 1].log[logs_offset:]
        return SimpleNamespace(log_entries=[SimpleNamespace(message=line) for line in log[:100]])


def ids(build: int) -> str:
    """What the SDK logs first of a build."""
    return f'Template created with ID: one, Build ID: {build}'


@pytest.fixture
def e2b(registry: Registry, monkeypatch: pytest.MonkeyPatch) -> _E2B:
    e2b = _E2B()
    monkeypatch.setattr(Template, 'build', e2b.build)
    monkeypatch.setattr(Template, 'get_build_status', e2b.get_build_status)
    return e2b


def _image() -> str:
    from deepgym.sandboxes.e2b.images import image_template

    return image_template('python:stable')[0]


def _error() -> str:
    with pytest.raises(SandboxError) as failed:
        _image()
    return str(failed.value)


def test_the_image_is_built_once_more(e2b: _E2B, caplog: pytest.LogCaptureFixture) -> None:
    e2b.builds = [_Build(SAID, MAKE), _Build(None)]
    assert e2b.names == [_image()] * 2
    assert [record.getMessage() for record in caplog.records] == [AGAIN]


def test_the_second_build_is_the_last_one(e2b: _E2B, caplog: pytest.LogCaptureFixture) -> None:
    e2b.builds = [_Build(SAID, MAKE)] * 2
    assert _error() == REQUESTED + SAID + ADVICE + MADE
    assert [record.getMessage() for record in caplog.records] == [AGAIN]


def test_the_error_is_that_of_the_second_build(e2b: _E2B) -> None:
    e2b.builds = [_Build(SAID, MAKE), _Build('exit status 3', _log(_run('exit 3')))]
    assert _error() == f'{REQUESTED}exit status 3\nThe command: RUN exit 3\nIt printed nothing.'


def test_an_image_that_is_refused_is_not_built_again(e2b: _E2B) -> None:
    e2b.builds = [_Build(SAID, [*MAKE, f'{REFUSAL}no python3'])]
    with pytest.raises(IncompatibleTaskError, match='no python3$'):
        _image()


def test_both_builds_are_recorded_under_one_name(e2b: _E2B) -> None:
    """The first with its whole log, since a step that is done prints nothing in the second."""
    from deepgym.sandboxes.e2b.images import record_builds

    e2b.builds = [_Build(SAID, MAKE, MAKE[1:]), _Build(None, ['CACHED'])]
    built, kept, logs = [], [], []
    with record_builds(built, kept, logs):
        name = _image()
    assert (built, kept, e2b.names) == ([name], [], [name, name])
    assert logs == [ids(1), *MAKE, ids(2), 'CACHED']


def test_an_interrupted_second_build_is_recorded_too(e2b: _E2B) -> None:
    from deepgym.sandboxes.e2b.images import record_builds

    e2b.builds = [_Build(SAID, MAKE), _Build(KeyboardInterrupt, ['CACHED'])]
    built, logs = [], []
    with pytest.raises(KeyboardInterrupt), record_builds(built, [], logs):
        _image()
    assert e2b.names == built * 2
    assert logs == [ids(1), *MAKE, ids(2), 'CACHED']


@pytest.mark.parametrize(
    ('log', 'read', 'pages'),
    [
        pytest.param(MAKE, MAKE[1:], 1, id='a line was missing'),
        pytest.param([*_numbered(250), *MAKE], [*_numbered(249), *MAKE], 3, id='a long log'),
        pytest.param([*MAKE, *_numbered(5000)], MAKE, 1, id='a later step goes on printing'),
    ],
)
def test_the_log_is_read_again_to_name_the_step(
    log: Sequence[str], read: Sequence[str], pages: int, e2b: _E2B
) -> None:
    """While the build runs the SDK misses lines of it, and gets others twice."""
    e2b.builds = [_Build(SAID, log, read)] * 2
    assert _error() == REQUESTED + SAID + ADVICE + MADE
    assert e2b.pages == pages


def test_e2bs_error_is_told_without_its_log(e2b: _E2B, monkeypatch: pytest.MonkeyPatch) -> None:
    e2b.builds = [_Build(SAID, MAKE)] * 2
    monkeypatch.delattr(Template, 'get_build_status')
    assert _error() == REQUESTED + SAID + ADVICE + MADE


@pytest.mark.parametrize(
    ('log', 'below'),
    [
        pytest.param(
            [*MAKE, *(_run('make test'), *_printed('th\ufffd')), 'Build finished, took 15s'],
            MADE,
            id='all steps work',
        ),
        pytest.param(
            [*MAKE, *_log(_run('exit 3'), why='exit status 3')],
            f'{MADE}\nThe build log ends with another error: exit status 3'
            '\nThe command: RUN exit 3',
            id='a later step fails',
        ),
        pytest.param(
            [_run('make'), *_printed(f'{"a" * 99}\rb\ufffd\t{"c" * 99}')],
            f'\nThe command: RUN make{AROUND}\n> b\ufffd      {"c" * 59}',
            id='a long line',
        ),
        pytest.param(
            [_run('env'), *_printed('TOKEN=a1b2c3d4e5\ufffd')],
            '\nThe command: RUN env',
            id='in a secret',
        ),
        pytest.param(
            [
                *(_run('echo Mai-2031-x'), *_printed("KEY = 'Mai-2031-x'", 'Mai-2031-x caf\ufffd')),
                'Build failed: Mai-2031-x',
            ],
            f'\nThe command: RUN echo [REDACTED]{AROUND}\n> [REDACTED] caf\ufffd\n'
            'The build log ends with another error: [REDACTED]\nThe command: RUN echo [REDACTED]\n'
            "The end of the build log:\n> KEY = '[REDACTED]'\n> [REDACTED] caf\ufffd",
            id='beside a secret',
        ),
        pytest.param(
            [OURS, *_printed('caf\ufffd')], f'{AROUND}\n> caf\ufffd', id='a step of our own'
        ),
        pytest.param([_run('make')], '', id='the log does not show it'),
        pytest.param(_printed('caf\ufffd'), f'{AROUND}\n> caf\ufffd', id='no step is shown'),
        pytest.param(
            ['[builder 3/5] RUN one', *_printed('caf\ufffd')],
            f'{AROUND}\n> caf\ufffd',
            id='its step is not shown',
        ),
        pytest.param(
            [_run('make'), '[builder 5/5] RUN two', *_printed('caf\ufffd')],
            f'\nThe command: RUN make{AROUND}\n> caf\ufffd',
            id='it comes after the next step',
        ),
        pytest.param(
            [_run('make'), 'Running start command: run', '[start] [stdout]: caf\ufffd'],
            f'\nThe command: run{AROUND}\n> caf\ufffd',
            id='the CMD',
        ),
    ],
)
def test_the_error_names_the_step(log: list[str], below: str, e2b: _E2B) -> None:
    """E2B goes on with the steps after it, so another one can have failed too."""
    e2b.builds = [_Build(SAID, log)] * 2
    assert _error() == REQUESTED + SAID + ADVICE + below
