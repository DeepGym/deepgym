"""A step of an E2B build that fails. E2B's own error gives only its exit status, so DeepGym's says
which line it was and ends with the last lines of E2B's log."""

from __future__ import annotations

import asyncio
import sys
from contextlib import nullcontext
from pathlib import Path

import pytest

from deepgym import AsyncDeepGym, DeepGym
from deepgym.exceptions import SandboxError
from deepgym.harbor import HarborEnvironment
from deepgym.sandboxes.image_steps import SEAL
from deepgym.sandboxes.protocol import SandboxResources
from deepgym.screen_table import no_verdict_lines
from tests.e2b_image_support import Registry, Template, stub_registry  # noqa: F401
from tests.test_harbor_task_config import task_folder

SAID = f'E2B build requested {SandboxResources()}: failed to run command: exit status 3'
HASH = 'ab9839955e64cccbf8aef33f5627925e43af534faad4156a435c833a0a9db6a0'
OURS = f'[builder 4/5] RUN {SEAL} root [{HASH}]'
"""A step of DeepGym's own, which gives its user."""
START = 'start command failed: error running start command: exit status 1'
COPY = 'failed to move files in sandbox: exit status 1'
SERVER = ('Running start command: python3 app.py', 'Waiting for template to be ready: sleep 20')


def _log(run: str, *printed: str, why: str = 'failed to run command: exit status 3') -> list[str]:
    """E2B's log of a build whose step *run*, as the log names it, *printed* that and failed."""
    return [
        'Template created with ID: 3y6n4jjptnohs9733pzg, Build ID: 768716d9',
        f'CACHED [builder 2/5] WORKDIR /app [{HASH}]',
        f'[builder 3/5] RUN echo this one works [{HASH}]',
        '[builder 3/5] [stdout]: this one works',
        run,
        'Updating envd to version v0.14.0',
        *printed,
        f'Build failed: {why}',
        'Build finished',
    ]


def _run(line: str) -> str:
    return f'[builder 4/5] RUN {line} [{HASH}]'


def _printed(*lines: str) -> list[str]:
    return [f'[builder 4/5] [stdout]: {line}' for line in lines]


def _numbered(count: int) -> list[str]:
    return _printed(*(str(number) for number in range(1, count + 1)))


def _shown(numbers: range) -> str:
    return ''.join(f'\n> {number}' for number in numbers)


@pytest.fixture(autouse=True)
def fails(registry: Registry) -> None:
    Template.failure = sys.modules['e2b'].BuildException('failed to run command: exit status 3')


def _error(log: list[str], dockerfile: str | None = None, folder: Path | None = None) -> str:
    """What the error says of an image whose build wrote *log*."""
    from deepgym.sandboxes.e2b.images import build_context, image_template

    Template.log = log
    with pytest.raises(SandboxError) as failed:
        if dockerfile is None:
            image_template('python:stable')
        else:
            (folder / 'Dockerfile').write_text(dockerfile, encoding='utf-8')
            build_context(folder)
    return str(failed.value)


@pytest.mark.parametrize(
    ('log', 'below'),
    [
        pytest.param(
            _log(_run('make'), '[builder 4/5] [stdout]: cc a.c', '[builder 4/5] [stderr]: no a.c'),
            '\nThe command: RUN make\nThe end of the build log:\n> cc a.c\n> no a.c',
            id='it says why',
        ),
        pytest.param(
            _log(_run('exit 3')),
            '\nThe command: RUN exit 3\nIt printed nothing.',
            id='it prints nothing',
        ),
        pytest.param(
            _log(_run('seq 20'), *_numbered(20)),
            '\nThe command: RUN seq 20\nThe end of the build log:' + _shown(range(1, 21)),
            id='20 lines',
        ),
        pytest.param(
            _log(_run('seq 5000'), *_numbered(5000)),
            '\nThe command: RUN seq 5000\nThe last 20 lines of the build log:'
            + _shown(range(4981, 5001)),
            id='5,000 lines',
        ),
        pytest.param(
            _log(OURS, '[builder 4/5] [stderr]: E: no such package'),
            '\nThe end of the build log:\n> E: no such package',
            id='a step of our own',
        ),
        pytest.param(_log(OURS), '\nIt printed nothing.', id='a step of our own prints nothing'),
        pytest.param(
            _log(_run('curl a.b'), '[builder 4/5] [stderr]: 1%\r 50%\r\tdone'),
            '\nThe command: RUN curl a.b\nThe end of the build log:\n>         done',
            id='a progress bar',
        ),
        pytest.param(
            _log(_run('<<EOT\necho one\nexit 3\nEOT'), '[builder 4/5] [stdout]: one'),
            '\nThe command, line 1 of 4: RUN <<EOT\nThe end of the build log:\n> one',
            id='a line with a heredoc',
        ),
        pytest.param(
            _log(
                *(_run('make'), *SERVER, '[start] [stderr]: No module named flask'),
                *('Template is not ready: context: context canceled', 'Template is ready'),
                why=START,
            ),
            '\nThe command: python3 app.py\nThe end of the build log:\n> No module named flask',
            id='a CMD that fails',
        ),
        pytest.param(
            _log(_run('make'), *SERVER, 'Template is ready', why=START),
            '\nThe command: python3 app.py',
            id='a CMD that prints nothing',
        ),
        pytest.param(
            _log(f'[builder 4/5] COPY a /b/c   [{HASH}]', '[unpack] [stderr]: mkdir: /b', why=COPY),
            '\nThe command: COPY a /b/c\nThe end of the build log:\n> mkdir: /b',
            id='a COPY that fails',
        ),
        pytest.param(
            _log(_run('make'), '[builder 4/5] [stdout]: caf\ufffd'),
            '\nThe command: RUN make\nThe end of the build log:\n> caf\ufffd',
            id='a character that E2B could read',
        ),
        pytest.param([], '', id='an SDK without a log'),
        pytest.param(['Build failed: no space'], '', id='no step was reached'),
        pytest.param(_log(_run('make'))[:-2], '', id='E2B fails while a step goes on'),
    ],
)
def test_the_error_shows_the_end_of_the_failed_step(log: list[str], below: str) -> None:
    assert _error(log) == SAID + below


@pytest.mark.parametrize(
    ('dockerfile', 'log'),
    [
        pytest.param(
            'ARG DB_PASSWORD=Winter-2031-hunter2\nRUN ./migrate',
            _log(_run('./migrate'), '[builder 4/5] [stdout]: denied for Winter-2031-hunter2'),
            id='printed without its name',
        ),
        pytest.param(
            'RUN ./migrate',
            _log(
                _run('./migrate'),
                '[builder 4/5] [stdout]: DB_PASSWORD=Winter-2031-hunter2',
                *_numbered(19),
                '[builder 4/5] [stdout]: denied for Winter-2031-hunter2',
            ),
            id='its name is above the last lines',
        ),
        pytest.param(
            'RUN env\nRUN ./migrate',
            [
                *(_run('env'), *_printed("  DB_PASSWORD = 'Winter-2031-hunter2'")),
                *_log(_run('./migrate'), *_printed('denied for Winter-2031-hunter2')),
            ],
            id='an earlier step printed its name',
        ),
        pytest.param(
            'RUN ./migrate --password=Winter-2031-hunter2',
            _log(
                _run('./migrate --password=Winter-2031-hunter2'), '[builder 4/5] [stdout]: denied'
            ),
            id='in the line itself',
        ),
    ],
)
def test_a_value_passed_to_the_build_is_hidden(
    dockerfile: str, log: list[str], tmp_path: Path
) -> None:
    said = _error(log, f'FROM python:stable\n{dockerfile}\n', tmp_path)
    assert 'denied' in said and '[REDACTED]' in said and 'hunter2' not in said


@pytest.mark.parametrize('works', [True, False])
def test_the_log_that_a_check_keeps_hides_secrets_too(works: bool, tmp_path: Path) -> None:
    """All else in build.log is as E2B gave it, whether the image was built or not."""
    from deepgym.sandboxes.e2b.images import build_context, record_builds

    def log(*printed: str) -> list[str]:
        return _log(_run('./migrate'), *(f'[builder 4/5] [stdout]: {line}' for line in printed))

    value, logs = 'Winter-2031-hunter2', []
    key = ('-----BEGIN PRIVATE KEY-----', 'MIIfake', 'fakefake', '-----END PRIVATE KEY-----')
    dockerfile = f'FROM python:stable\nARG DB_PASSWORD={value}\nRUN ./migrate'
    (tmp_path / 'Dockerfile').write_text(dockerfile, encoding='utf-8')
    known = ('  "password": "%s",', "SECRET_KEY = '%s'", "export SIGNING_KEY='%s'")  # by a name
    named = [line % f'Harbour-{at}741-lamp' for at, line in enumerate(known)]
    Template.log = log(f'denied for {value}', *key, *named, "  region: 'eu-7'", 'bye')
    Template.failure = None if works else Template.failure
    with record_builds([], [], logs), nullcontext() if works else pytest.raises(SandboxError):
        build_context(tmp_path)
    named = [line % '[REDACTED]' for line in known]
    assert logs == log('denied for [REDACTED]', '[REDACTED]', *named, "  region: 'eu-7'", 'bye')


def test_only_the_words_of_e2b_decide_what_failed() -> None:
    log = _log(_run('./check'), '[builder 4/5] [stdout]: Memory must be at most 8')
    assert _error(log).endswith('Memory must be at most 8')  # and it is no IncompatibleTaskError


@pytest.mark.parametrize(
    ('ends', 'told'),
    [(['no a.c', 'no a.c'], ''), (['no a.c', 'no b.c'], ', for example')],
    ids=['alike', 'two reasons'],
)
def test_a_screen_shows_the_whole_error_of_a_build(ends: list[str], told: str) -> None:
    errors = [_error(_log(OURS, f'[builder 4/5] [stderr]: {end}')) for end in ends]
    attempts = [{'score': None, 'reason': 'sandbox_error', 'details': said} for said in errors]
    crash = {'score': None, 'reason': 'verifier_error', 'details': 'It broke.\nTraceback'}

    assert no_verdict_lines([{'attempts': [*attempts, crash]}]) == [
        f'No verdict in 2 of 3 attempts{told}: {SAID}\nThe end of the build log:\n> no a.c',
        'No verdict in 1 of 3 attempts: It broke.',
    ]


@pytest.mark.parametrize('kind', [DeepGym, AsyncDeepGym])
def test_a_batch_tells_it_once(
    kind: type,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Whole for the first run with a reason, and not again if only a time or an id differs."""
    task = task_folder(tmp_path, '[environment]\ndocker_image="python:stable"')
    said = iter(['no a.c after 3 s', 'no a.c after 4 s', 'no b.c after 5 s'])
    build = Template.build.__func__

    def another(cls: type, *args: object, **options: object) -> None:
        cls.log = _log(_run('make'), f'[builder 4/5] [stderr]: {next(said)}')
        build(cls, *args, **options)

    monkeypatch.setattr(Template, 'build', classmethod(another))
    ended = kind(mode='e2b').run_batch(
        HarborEnvironment.from_dir(task), ['true'] * 3, max_parallel=1
    )
    batch = asyncio.run(ended) if asyncio.iscoroutine(ended) else ended

    first, _, third = (run.output for run in batch.results)
    assert first.endswith('\n> no a.c after 3 s') and third.endswith('\n> no b.c after 5 s')
    told = [record.args[1] for record in caplog.records if 'failed: ' in record.msg]
    assert told == [first, SAID, third]
