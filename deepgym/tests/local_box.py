"""A session's sandbox whose commands run on this machine."""

from __future__ import annotations

import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

import deepgym.session as session_module
from deepgym.sandboxes import TRUSTED_PATH, ExecResult
from deepgym.session import SandboxBackend
from tests.test_sandboxes import _USERS, FakeSandbox

E2B, DAYTONA = ('/bin/bash', '-l', '-c'), ('/bin/zsh', '-c')
"""How the two start a command. The others do it with ``/bin/sh -c``."""
IMAGE = {
    **{'HOME': '/root', 'PATH': '/opt/tool:/usr/bin:/bin', 'LANG': 'C'},
    **{'BASH_ENV': '/opt/env', 'MODE': 'fast'},
}
"""The variables of its image."""


class LocalBox(FakeSandbox):
    """Root, the agent and the verifier are all this machine's user here. What a session's setup
    runs is answered from the script; what comes after it, once *live*, runs, but for a kill."""

    def __init__(self, start: Sequence[str]) -> None:
        image = ''.join(f'{name}={value}\0' for name, value in IMAGE.items())
        super().__init__(True, [_USERS, ('/usr/bin/env -0', image)])
        self.start, self.live = start, False
        self.envs: list[dict[str, str]] = []
        self.printed: list[str] = []

    def exec(
        self,
        command: str,
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> ExecResult:
        if not self.live or 'kill' in command:
            return super().exec(command, env=env)
        self.envs.append(dict(env or {}))
        given = IMAGE | self.envs[-1]
        if self.start == E2B:  # its client gives root's PATH for an empty one, and exits at the end
            command, given['PATH'] = f'{command}\nexit', given['PATH'] or TRUSTED_PATH
        ran = subprocess.run(
            [*self.start, command],
            cwd=cwd,
            env=given,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        self.printed.append(ran.stdout + ran.stderr)
        return ExecResult(ran.returncode, self.printed[-1])

    def upload(self, content: bytes, path: str) -> None:
        super().upload(content, path)
        if self.live:  # as with a program that the provider starts for it
            self.envs.append(dict(self.cleared))
            Path(path).write_bytes(content)


def local_box_backend(
    folder: Path, monkeypatch: pytest.MonkeyPatch, start: Sequence[str] = E2B
) -> tuple[SandboxBackend, LocalBox]:
    """A session's backend in such a sandbox, with all its folders in *folder*."""
    names = {'_STAGING_DIR': 'staging', '_VERIFIER_DIR': 'verifier', '_AGENT_HOME': 'home'}
    for constant, name in names.items():
        (folder / name).mkdir()
        monkeypatch.setattr(session_module, constant, str(folder / name))
    (folder / 'work').mkdir()
    backend = SandboxBackend(box := LocalBox(start))
    backend._workdir = str(folder / 'work')
    backend._as_agent = backend._as_agent_in_workdir = backend._agent_drop = '/usr/bin/env'
    backend._as_verifier = '/usr/bin/env'
    box.live = True
    return backend, box
