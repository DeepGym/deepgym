"""A stand-in for Daytona's client and its Windows sandboxes, answered in memory: no sandbox,
no network. Commands arrive as PowerShell -EncodedCommand lines, which it decodes and answers
by what the script does; a task started in the desktop session runs at once. The grader's
Linux sandbox is test_sandboxes' stand-in, whose verifier passes unless
:meth:`WindowsDaytona.says` otherwise."""

import base64
import re
import types
from collections.abc import Callable, Iterator

import pytest

from deepgym import DeepGym
from tests.test_sandboxes import _DAYTONA_USERS, _STAGE, FakeDaytona

WORKDIR = 'C:\\deepgym\\'
ARCHIVE = 'C:\\deepgym-harness\\capture.tgz'
# Only the grader's verifier command sets its deadline this way.
VERIFY = 'DEEPGYM_DEADLINE=$(( $(date +%s)'

Answer = tuple[int, str]


def recorder(
    events: list[tuple], timeouts: dict[str, float | None]
) -> Callable[[str], Callable[..., None]]:
    """Make stand-in computer-use calls: the call named *name* puts its name and arguments in
    *events*, in order, and its last ``request_timeout`` in *timeouts*."""

    def record(name: str) -> Callable[..., None]:
        def call(*args: object, request_timeout: float | None = None, **options: object) -> None:
            events.append((name, *args, *options.values()))
            timeouts[name] = request_timeout

        return call

    return record


class WindowsBox:
    """One Windows sandbox: its files, the scripts it ran and its desktop's input."""

    def __init__(self, params: object) -> None:
        self.id = 'windows-box'
        self.params = params
        self.snapshot = getattr(params, 'snapshot', None)  # what a trace records it booted
        self.state = 'started'
        self.spot_evicted_at = self.queue_timed_out_at = None
        self.files: dict[str, bytes] = {}
        # In order: ('exec', script), ('task', its script), and each computer-use call.
        self.events: list[tuple] = []
        self.timeouts: dict[str, float | None] = {}  # the last request_timeout of each call
        # A script that contains a needle gets its answer, or raises it.
        self.answers: dict[str, Answer | Exception] = {}
        # What a script run in the desktop session prints and exits with.
        self.desktop: Callable[[str], Answer] = lambda script: (0, '')
        self.finishes = True  # False: a desktop task never ends
        self.process = types.SimpleNamespace(exec=self._exec)
        self.fs = types.SimpleNamespace(
            upload_file=lambda data, path: self.files.__setitem__(path, data),
            download_file_stream=self._download,
        )
        record = recorder(self.events, self.timeouts)
        self.computer_use = types.SimpleNamespace(
            start=record('start'),
            mouse=types.SimpleNamespace(
                click=record('click'), move=record('move'), drag=record('drag'),
                scroll=record('scroll'),
            ),
            keyboard=types.SimpleNamespace(
                type=record('type'), press=record('press'), hotkey=record('hotkey')
            ),
            screenshot=types.SimpleNamespace(
                take_compressed=lambda *a, **k: types.SimpleNamespace(screenshot='cG5n')
            ),
        )  # fmt: skip

    @property
    def scripts(self) -> list[str]:
        """The PowerShell scripts it ran as SYSTEM, in order."""
        return [event[1] for event in self.events if event[0] == 'exec']

    def refresh_data(self) -> None:
        pass

    def refresh_activity(self, **kwargs: object) -> None:
        pass

    def _exec(self, command: str, timeout: int | None = None) -> types.SimpleNamespace:
        encoded = command.rpartition(' -EncodedCommand ')[2]
        script = base64.b64decode(encoded).decode('utf-16-le')
        self.events.append(('exec', script))
        code, output = self._answer(script)
        return types.SimpleNamespace(exit_code=code, result=output)

    def _answer(self, script: str) -> Answer:
        for needle, answer in self.answers.items():
            if needle in script:
                if isinstance(answer, Exception):
                    raise answer
                return answer
        if script.rstrip().endswith("'root'"):
            return 0, 'root\r\n'
        if base := re.search(r"\$base = '([^']+)'", script):
            return self._task(script, base[1])
        if 'tar.exe' in script:  # "packs" what the work directory holds; prints its size
            held = sorted(
                (path, data) for path, data in self.files.items() if path.startswith(WORKDIR)
            )
            self.files[ARCHIVE] = packed = repr(held).encode()
            return 0, f'{len(packed)}\r\n'
        return 0, ''

    def _task(self, script: str, base: str) -> Answer:
        """Start, wait for or stop the desktop task at *base*."""
        if 'New-ScheduledTaskAction' in script:
            self.events.append(('task', self.files[f'{base}.ps1'].decode('utf-8-sig')))
            if self.finishes:
                code, output = self.desktop(self.files[f'{base}.ps1'].decode('utf-8-sig'))
                self.files[f'{base}.out'] = output.encode()
                self.files[f'{base}.exit'] = str(code).encode()
            return 0, ''
        if 'Stop-ScheduledTask' in script:
            self.events.append(('task stopped',))
            return 0, 'so far\r\n'
        if f'{base}.exit' not in self.files:
            return 0, 'deepgym-task running\r\n'
        out = self.files[f'{base}.out'].decode().replace('\n', '\r\n')
        return 0, f'deepgym-task exit {self.files[f"{base}.exit"].decode()}\r\n{out}'

    def _download(self, path: str) -> Iterator[bytes]:
        data = self.files[path]
        for start in range(0, len(data), 64):
            yield data[start : start + 64]


class WindowsDaytona:
    """Stands in for the Daytona client: a Windows snapshot gives a new WindowsBox, Daytona's
    default snapshot (the grader's) one of test_sandboxes' Linux stand-ins."""

    def __init__(self) -> None:
        self.boxes: list[WindowsBox] = []
        self.deleted: list[str] = []
        self.linux = FakeDaytona([_STAGE, _DAYTONA_USERS])
        self.linux.answers.insert(0, (VERIFY, '{"score": 1.0, "passed": true}'))

    @property
    def grader(self) -> types.SimpleNamespace:
        """The grader's Linux stand-in, once one was made."""
        return self.linux.boxes[-1]

    def says(self, verdict: str) -> None:
        """Make the grader's verifier print *verdict*."""
        self.linux.answers[0] = (VERIFY, verdict)

    def create(self, params: object, timeout: float = 60) -> object:
        if params.snapshot is None:
            return self.linux.create(params, timeout)
        self.boxes.append(WindowsBox(params))
        return self.boxes[-1]

    def delete(self, sandbox: object, timeout: float = 60, wait: bool = False) -> None:
        if isinstance(sandbox, WindowsBox):
            self.deleted.append(sandbox.id)
        else:
            self.linux.delete(sandbox, timeout, wait)

    def list(self, query: object = None, request_timeout: float | None = None) -> list[object]:
        """No sandbox is left behind by a create that failed."""
        return []


def windows_client(monkeypatch: pytest.MonkeyPatch) -> tuple[DeepGym, WindowsDaytona]:
    """A DeepGym client on Daytona whose Daytona is the stand-in, which drops no request after
    boot, so a session starts without waiting for one (see test_windows_session.py)."""
    pytest.importorskip('daytona')
    monkeypatch.setattr('deepgym.windows_session._BOOT_DROP_S', 0.0)
    client = WindowsDaytona()
    monkeypatch.setattr(DeepGym, '_init_daytona', staticmethod(lambda *args: client))
    return DeepGym(mode='daytona'), client
