"""Images made from Alpine: ``useradd`` warns there, on stderr, that ``/usr/sbin/nologin`` is
missing, and a sandbox returns that behind what the setup said. BusyBox has a ``timeout`` of its
own, which can't end a command as DeepGym asks for it."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from deepgym.exceptions import SandboxError
from deepgym.harbor import HarborTask
from deepgym.harbor.agent import run_agent
from deepgym.judge import sandbox_isolation
from deepgym.sandbox import run_judge_in_sandbox
from deepgym.sandboxes import ExecResult
from deepgym.sandboxes.availability import try_plain
from deepgym.session import SandboxBackend
from tests.test_harbor import HELLO
from tests.test_sandboxes import _JOB, _USERS, FakeSandbox

_WARNS = "useradd: Warning: missing or non-executable shell '/usr/sbin/nologin'\n" * 2
_GREETS = (
    'Welcome to image version 1\nlayers 10 20 30 1\n10 20 30 40 1\n'
    'It is a good day to run this gym here\n/opt/tools is where they are\n'
)
_BUSYBOX = (
    '/usr/bin/timeout: unrecognized option: kill-after=2\n'
    'BusyBox v1.37.0 (2025-11-21 22:40:56 UTC) multi-call binary.\n\n'
    'Usage: timeout [-s SIG] [-k KILL_SECS] SECS PROG ARGS\n'
)
_NOTHING = (
    'OCI runtime exec failed: exec failed: unable to start container process: exec: '
    '"/usr/bin/timeout": stat /usr/bin/timeout: no such file or directory: unknown\n'
)


def test_a_judge_reads_its_setup_between_a_greeting_and_a_warning() -> None:
    said = '0 999 987 /usr/bin/python3 1 -cap_0\n'
    assert sandbox_isolation(_GREETS + said + _WARNS) == sandbox_isolation(said)


def test_a_session_reads_its_setup_between_a_greeting_and_a_warning() -> None:
    needle, users = _USERS
    said = f'{_GREETS}task-limit 77\n{users}\n{_WARNS}'
    backend = SandboxBackend(FakeSandbox(network_blocked=True, answers=[(needle, said)]))
    assert (backend.workdir, backend._agent_uid, backend._task_limit) == ('/tmp/deepgym', 997, 77)


@pytest.mark.parametrize(
    ('said', 'error'),
    [
        ('0 999 987  1 -cap_0\n', 'The image has no python3, which runs the verifier'),
        ('', f'The judge setup gave no users: {_WARNS}'),
    ],
    ids=['no python', 'cut off'],
)
def test_a_judge_says_what_its_setup_lacks(said: str, error: str) -> None:
    with pytest.raises(SandboxError) as failed:
        sandbox_isolation(said + _WARNS)
    assert str(failed.value) == error


@pytest.mark.parametrize('said', [_BUSYBOX, _NOTHING], ids=['BusyBox', 'none'])
@pytest.mark.parametrize(
    'start',
    [
        lambda box: run_judge_in_sandbox(box, _JOB),
        SandboxBackend,
        lambda box: run_agent(box, HarborTask.from_dir(HELLO), 'true'),
        lambda box: try_plain(lambda: box),
    ],
    ids=['judge', 'session', 'Harbor', 'plain'],
)
def test_an_image_without_gnu_timeout_is_told_what_to_install(
    start: Callable[[FakeSandbox], object], said: str
) -> None:
    box = FakeSandbox(network_blocked=True, answers=[])
    box.exec = lambda command, **options: ExecResult(1, said)
    with pytest.raises(SandboxError) as failed:
        start(box)
    assert str(failed.value).endswith('Install coreutils in the image')
    assert 'Usage' not in str(failed.value)
