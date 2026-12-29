"""Stand-in E2B sandboxes and templates for ``deepgym harbor grade`` and ``deepgym check``
tests, and a way to run each command."""

from __future__ import annotations

import base64
import re
import sys
import threading
from collections.abc import Callable
from pathlib import Path

import pytest

from deepgym.cli import main
from deepgym.harbor import HarborEnvironment
from deepgym.sandboxes import ExecResult, SandboxTimeoutError
from tests.e2b_image_support import Registry, Template, stub_registry  # noqa: F401
from tests.test_harbor_isolation import _ENCODED, _PASS, _box
from tests.test_harbor_task_config import task_folder
from tests.test_sandboxes import FakeSandbox

FIX = b'--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-broken\n+fixed\n'
OTHER = b'--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-broken\n+mended\n'
STALE = b'--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-gone\n+fixed\n'
"""A diff whose context is not in the work directory: git apply exits 1 on it."""

RUN_TESTS = '/bin/bash -c /tests/test.sh'
GRADER_SETUP = 'rm -rf /logs/verifier && '
"""A command of a grader before the tests, which no agent's sandbox gets."""


def task_env(tmp_path: Path, extra: str = '') -> HarborEnvironment:
    """A task on a registry image, which E2B builds a template for, with declared outputs,
    so the grader restores them instead of resuming a snapshot; *extra* ends its task.toml."""
    config = 'artifacts=["output"]\n[environment]\ndocker_image="python:stable"\n' + extra
    return HarborEnvironment.from_dir(task_folder(tmp_path / 'task', config))


def grade_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *patches: bytes, options: str = ''
) -> int:
    """Run the command with *options* in *tmp_path* on a task and *patches*, written to
    a.diff, b.diff, ...; return its exit code."""
    task_env(tmp_path)
    monkeypatch.chdir(tmp_path)
    argv = ['deepgym', 'harbor', 'grade', 'task']
    for index, diff in enumerate(patches):
        name = f'{chr(ord("a") + index)}.diff'
        Path(name).write_bytes(diff)
        argv += ['--patch', name]
    return _exit_code(monkeypatch, [*argv, *options.split()])


def check_command(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *options: str,
    solution: bool = True,
    extra: str = '',
) -> int:
    """Run ``deepgym check task`` with *options* (``--mode e2b`` unless they name a mode) on
    :func:`task_env`'s task with *extra*, with a solve.sh if *solution*, HOME being
    *tmp_path*/home; return its exit code."""
    task_env(tmp_path, extra)
    if solution:
        (tmp_path / 'task' / 'solution').mkdir()
        (tmp_path / 'task' / 'solution' / 'solve.sh').write_text('echo done > output/answer\n')
    monkeypatch.setenv('HOME', str(tmp_path / 'home'))
    monkeypatch.chdir(tmp_path)
    mode = [] if '--mode' in options else ['--mode', 'e2b']
    return _exit_code(monkeypatch, ['deepgym', 'check', 'task', *mode, *options])


def _exit_code(monkeypatch: pytest.MonkeyPatch, argv: list[str]) -> int:
    """Run the CLI with *argv* and return its exit code."""
    monkeypatch.setattr(sys, 'argv', argv)
    try:
        main()
    except SystemExit as exc:
        return int(exc.code or 0)
    return 0


def check_logs(tmp_path: Path) -> Path:
    """Where :func:`check_command` has the check write its logs by default."""
    return tmp_path / 'home' / '.deepgym' / 'checks' / 'task'


def answered(script: bytes) -> bytes:
    """The diff an agent script from ``apply_script`` gives git apply, or any other script itself;
    b'' for the empty answer."""
    found = re.search(rb"echo '([A-Za-z0-9+/=]*)' \| base64 -d \| LC_ALL=C git apply", script)
    return base64.b64decode(found[1]) if found else script


class E2B:
    """E2B for a grade: every sandbox is a fresh fake, booted from the image asked for. Each
    one's image and whether it was given internet are in :attr:`images` and :attr:`internet`.

    An agent script runs :attr:`act` on its sandbox and its diff, or itself if it applies none,
    then prints :attr:`printed` and exits: :attr:`exits` names the code for a diff or a script
    (None: it outruns its timeout), 0 for any other.
    A command that contains a needle of :attr:`codes` exits with its code. Templates and
    snapshots that the client deletes are listed in :attr:`deleted_templates`;
    :attr:`most_open` is the most sandboxes that were open at once.
    """

    def __init__(self) -> None:
        self.answers: tuple[tuple[str, str], ...] = (_PASS,)
        self.exits: dict[bytes, int | None] = {STALE: 1}
        self.codes: dict[str, int] = {}
        self.act: Callable[[FakeSandbox, bytes], None] = lambda box, diff: None
        self.printed = ''
        self.boxes: list[FakeSandbox] = []
        self.images: list[str | None] = []
        self.internet: list[bool] = []
        self.deleted_templates: list[str] = []
        self.most_open = 0
        self._lock = threading.Lock()

    def open(
        self, provider: str, image: str | None = None, *, internet: bool = False
    ) -> FakeSandbox:
        box = _box(_ENCODED, *self.answers, ('pwd', '/app'))
        box.delete_result = True
        with self._lock:
            box.id = f'box-{len(self.boxes)}'
            self.boxes.append(box)
            self.images.append(image)
            self.internet.append(internet)
            self.most_open = max(self.most_open, sum(not b.deleted for b in self.boxes))
        uploads: dict[str, bytes] = {}
        upload, exec_ = box.upload, box.exec

        def keep(content: bytes, path: str) -> None:
            uploads[path] = content
            upload(content, path)

        def run(command: str, **kwargs: object) -> ExecResult:
            result = exec_(command, **kwargs)
            if 'agent.sh' in command:
                answer = answered(uploads['/opt/deepgym-harbor/agent.sh'])
                self.act(box, answer)
                if (code := self.exits.get(answer, 0)) is None:
                    raise SandboxTimeoutError('command exceeded its timeout')
                return ExecResult(code, self.printed)
            codes = [code for needle, code in self.codes.items() if needle in command]
            return ExecResult(codes[0], result.output) if codes else result

        box.upload, box.exec = keep, run  # type: ignore[method-assign]
        return box

    def agents(self) -> list[FakeSandbox]:
        return [box for box in self.boxes if any('agent.sh' in c for c in box.commands)]

    def graders(self) -> list[FakeSandbox]:
        return [box for box in self.boxes if any(RUN_TESTS in c for c in box.commands)]


@pytest.fixture(name='e2b')
def e2b_fixture(registry: Registry, monkeypatch: pytest.MonkeyPatch) -> E2B:
    service = E2B()
    monkeypatch.setattr('deepgym.core.open_sandbox', service.open)

    def delete(name: str) -> None:
        service.deleted_templates.append(name)
        Template.builds.pop(name, None)

    monkeypatch.setattr(sys.modules['e2b'].Sandbox, 'delete_snapshot', delete, raising=False)
    return service
