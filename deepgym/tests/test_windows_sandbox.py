"""Daytona Windows sandboxes and their desktop, against the stand-in in windows_stand_in.py.

No live sandbox here; the live smoke on a real Windows snapshot is test_windows_live.py.
"""

import pytest

from deepgym import Action, ComputerUseEnvironment
from deepgym.exceptions import ActionError, SandboxDiedError, SandboxError
from deepgym.sandboxes import SandboxTimeoutError
from deepgym.sandboxes.daytona import WindowsDesktop, WindowsSandbox, windows
from deepgym.sandboxes.daytona.windows import DownloadLimitError
from tests.windows_stand_in import WindowsBox, WindowsDaytona

daytona = pytest.importorskip('daytona')

ENV = ComputerUseEnvironment(task='t', os='windows', snapshot='windows-large')
BAD_GATEWAY = daytona.DaytonaBadGatewayError('bad gateway', status_code=502)


@pytest.fixture
def box() -> WindowsSandbox:
    return WindowsSandbox(WindowsDaytona(), ENV)


def _stand_in(box: WindowsSandbox) -> WindowsBox:
    return box._sandbox


def _flaky(owner: object, name: str, *errors: Exception) -> list[tuple]:
    """Make ``owner.name`` raise *errors* on its first calls, then answer as before; return
    the calls."""
    calls: list[tuple] = []
    answer = getattr(owner, name)

    def call(*args: object, **kwargs: object) -> object:
        calls.append(args)
        if len(calls) <= len(errors):
            raise errors[len(calls) - 1]
        return answer(*args, **kwargs)

    setattr(owner, name, call)
    return calls


def test_a_new_sandbox_runs_commands_as_system_with_no_sudo_or_staging(box: WindowsSandbox) -> None:
    stand_in = _stand_in(box)
    box.upload(b'x', 'C:\\deepgym\\a.txt')

    assert len(stand_in.scripts) == 1 and stand_in.scripts[0].endswith("'root'")
    assert "-Force -Path 'C:\\deepgym-harness'" in stand_in.scripts[0]  # where tasks write
    assert stand_in.files == {'C:\\deepgym\\a.txt': b'x'}
    params = stand_in.params
    assert (params.snapshot, params.network_block_all, params.ephemeral) == (
        'windows-large',
        True,
        True,
    )
    assert 'deepgym_sandbox' in params.labels


def test_exec_runs_powershell_that_stops_at_the_first_error_from_cwd(box: WindowsSandbox) -> None:
    assert box.exec('Get-Date', cwd="C:\\it's", timeout=5).exit_code == 0

    script = _stand_in(box).scripts[-1]
    assert "$ErrorActionPreference = 'Stop'" in script and 'trap {' in script
    assert script.endswith("Set-Location -LiteralPath 'C:\\it''s'\nGet-Date")


def test_exec_refuses_an_environment_and_a_line_cmd_cannot_take(box: WindowsSandbox) -> None:
    with pytest.raises(SandboxError, match='ignores'):
        box.exec('Get-Date', env={'A': '1'})
    with pytest.raises(ValueError, match='over 8191'):
        box.exec('x' * 4000)


@pytest.mark.parametrize(
    'dropped',
    [
        BAD_GATEWAY,
        daytona.DaytonaError('unavailable', status_code=503),
        daytona.DaytonaConnectionError('connection reset'),
    ],
)
def test_a_request_daytona_drops_is_sent_again(
    box: WindowsSandbox, monkeypatch: pytest.MonkeyPatch, dropped: Exception
) -> None:
    monkeypatch.setattr(windows.time, 'sleep', lambda seconds: None)
    stand_in = _stand_in(box)
    execs = _flaky(stand_in.process, 'exec', dropped)
    uploads = _flaky(stand_in.fs, 'upload_file', dropped)
    downloads = _flaky(stand_in.fs, 'download_file_stream', dropped)

    assert box.exec("'ok'").exit_code == 0
    box.upload(b'x', 'C:\\x')
    assert box.download('C:\\x', 1) == b'x'
    assert (len(execs), len(uploads), len(downloads)) == (2, 2, 2)


@pytest.mark.parametrize(
    'error',
    [
        daytona.DaytonaConnectionTimeoutError('connect timed out'),
        daytona.DaytonaBadRequestError('bad', status_code=400),
        daytona.DaytonaAuthenticationError('key refused', status_code=401),
    ],
)
def test_a_timeout_or_a_refusal_is_not_sent_again(box: WindowsSandbox, error: Exception) -> None:
    calls = _flaky(_stand_in(box).process, 'exec', error)

    # Before its deadline a timeout is the transport's, not the command's: raised as is.
    with pytest.raises(type(error)):
        box.exec("'ok'", timeout=5)
    assert len(calls) == 1


@pytest.mark.parametrize(
    ('error', 'raised'),
    [
        (daytona.DaytonaConnectionTimeoutError('read timed out'), SandboxTimeoutError),
        (BAD_GATEWAY, daytona.DaytonaBadGatewayError),  # past it, still the provider's
    ],
)
def test_only_a_timeout_past_the_deadline_is_the_commands(
    box: WindowsSandbox, monkeypatch: pytest.MonkeyPatch, error: Exception, raised: type
) -> None:
    monkeypatch.setattr(windows, '_RETRY_S', -1.0)

    def slow(command: str, timeout: int | None = None) -> None:
        windows.time.sleep(0.05)
        raise error

    _stand_in(box).process.exec = slow
    with pytest.raises(raised):
        box.exec("'ok'", timeout=0.01)


def test_a_stopped_sandbox_is_dead_whatever_the_call(box: WindowsSandbox) -> None:
    stand_in = _stand_in(box)
    stand_in.state = 'stopped'
    gone = daytona.DaytonaError('sandbox not running')
    for owner, name in ((stand_in.process, 'exec'), (stand_in.fs, 'upload_file')):
        _flaky(owner, name, gone)
    _flaky(stand_in.fs, 'download_file_stream', gone)

    for call in (lambda: box.exec("'ok'"), lambda: box.upload(b'x', 'C:\\x')):
        with pytest.raises(SandboxDiedError):
            call()
    with pytest.raises(SandboxDiedError):
        box.download('C:\\x', 1)


def test_powershell_strings_double_every_quote_powershell_ends_one_at() -> None:
    assert windows.powershell_string("C:\\Bob's \u2018notes\u2019") == (
        "'C:\\Bob''s \u2018\u2018notes\u2019\u2019'"
    )


def test_a_request_dropped_past_the_retry_time_fails(
    box: WindowsSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(windows, '_RETRY_S', -1.0)
    calls = _flaky(_stand_in(box).process, 'exec', BAD_GATEWAY)

    with pytest.raises(daytona.DaytonaBadGatewayError):
        box.exec("'ok'")
    assert len(calls) == 1


def test_a_download_stops_reading_past_its_limit(box: WindowsSandbox) -> None:
    _stand_in(box).files['C:\\f'] = b'x' * 200
    assert box.download('C:\\f', 200) == b'x' * 200

    read: list[bytes] = []
    _stand_in(box).fs.download_file_stream = lambda path: (
        read.append(chunk) or chunk for chunk in [b'x' * 64] * 1000
    )
    with pytest.raises(DownloadLimitError, match='over 100 bytes'):
        box.download('C:\\f', 100)
    assert len(read) == 2  # never the whole file: it is held in memory


def test_a_desktop_script_runs_once_as_the_desktop_user_in_its_session(box: WindowsSandbox) -> None:
    stand_in = _stand_in(box)
    stand_in.desktop = lambda script: (3, 'hello\n')

    assert tuple(box.run_in_desktop('Write-Output hello', 30)) == (3, 'hello\n')
    script = next(path for path in stand_in.files if path.endswith('.ps1'))
    assert stand_in.files[script].startswith(b'\xef\xbb\xbf')  # UTF-8, as PowerShell 5.1 reads it
    task = next(event[1] for event in stand_in.events if event[0] == 'task')
    assert task.endswith('UTF8Encoding]::new($false)\nWrite-Output hello')
    start = next(s for s in stand_in.scripts if 'New-ScheduledTaskAction' in s)
    assert '-LogonType Interactive -RunLevel Highest' in start
    assert '-WindowStyle Hidden -File' in start and '-Priority 4' in start
    # A start sent again finds it started, and its runner runs the script once.
    assert 'if (Test-Path -LiteralPath "$base.started") { exit 0 }' in start
    assert '.started`" exit /b 0",\n  "echo.>' in start


def test_a_desktop_task_is_read_from_its_status_line(box: WindowsSandbox) -> None:
    status = "'deepgym-task exit ' +"  # only the wait for the task prints its status
    _stand_in(box).answers[status] = (0, '#< CLIXML\r\ndeepgym-task exit 4\r\nhello\r\n')

    assert tuple(box.run_in_desktop('Get-Date', 30)) == (4, 'hello\n')


def test_a_desktop_script_that_outruns_its_time_is_stopped(box: WindowsSandbox) -> None:
    stand_in = _stand_in(box)
    stand_in.finishes = False

    with pytest.raises(SandboxTimeoutError) as timed_out:
        box.run_in_desktop('Start-Sleep 99', 0.01)
    assert timed_out.value.output == 'so far\r\n'
    assert ('task stopped',) in stand_in.events
    stop = next(s for s in stand_in.scripts if 'Stop-ScheduledTask' in s)
    assert 'Stop-Process -Id $_.ProcessId' in stop  # and the PowerShell its runner started


def test_a_desktop_task_that_cannot_start_is_a_sandbox_error(box: WindowsSandbox) -> None:
    _stand_in(box).answers['New-ScheduledTaskAction'] = (1, 'nobody is logged on to the desktop')

    with pytest.raises(SandboxError, match='nobody is logged on'):
        box.run_in_desktop('Get-Date', 1)


@pytest.fixture
def desktop(box: WindowsSandbox) -> WindowsDesktop:
    return WindowsDesktop(box, 30, 60)


def test_a_lone_key_is_pressed_and_a_chord_is_a_hotkey(
    box: WindowsSandbox, desktop: WindowsDesktop
) -> None:
    desktop.act(Action(action_type='key', content='Enter'))
    desktop.act(Action(action_type='key', content='CTRL+s'))

    assert _stand_in(box).events[-2:] == [('press', 'Enter'), ('hotkey', 'CTRL+s')]


@pytest.mark.parametrize('chord', ['foo', 'ctrl+foo', 'cmd++'])
def test_a_key_daytona_does_not_name_is_refused_before_it_is_sent(
    box: WindowsSandbox, desktop: WindowsDesktop, chord: str
) -> None:
    with pytest.raises(ActionError, match='unknown'):
        desktop.act(Action(action_type='key', content=chord))
    assert not {'press', 'hotkey'} & {event[0] for event in _stand_in(box).events}


def test_a_drag_is_the_desktop_users_own_press_moves_and_release(
    box: WindowsSandbox, desktop: WindowsDesktop
) -> None:
    desktop.act(Action(action_type='drag', x=10, y=20, to_x=110, to_y=220))

    stand_in = _stand_in(box)
    task = next(event[1] for event in stand_in.events if event[0] == 'task')
    assert "$ErrorActionPreference = 'Stop'" in task  # a drag that didn't happen fails
    assert 'SetCursorPos(10, 20)' in task and '(110 - 10) * $i / 20' in task
    assert task.index('mouse_event(2,') < task.index('(220 - 20)') < task.index('mouse_event(4,')
    assert 'drag' not in stand_in.timeouts  # Daytona's own drag draws nothing on Windows

    stand_in.desktop = lambda script: (1, 'no desktop')
    with pytest.raises(SandboxError, match='no desktop'):
        desktop.act(Action(action_type='drag', x=1, y=1, to_x=2, to_y=2))


def test_other_actions_go_to_daytona_computer_use(
    box: WindowsSandbox, desktop: WindowsDesktop
) -> None:
    desktop.act(Action(action_type='click', x=5, y=6), timeout=3)

    assert _stand_in(box).events[-1] == ('click', 5, 6)
    assert _stand_in(box).timeouts['click'] == 3
