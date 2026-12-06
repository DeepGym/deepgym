"""The check that a Harbor task's tests/test.sh can start runs its "#!" line alone, as
test.sh will run, so the kernel reads the line itself. These tests run that check here."""

import os
import subprocess
import sys
import time
from collections.abc import Mapping
from pathlib import Path

import pytest

from deepgym.exceptions import SandboxError, VerifierError
from deepgym.harbor import grading
from deepgym.harbor.grading import (
    _FIRST_LINE,
    _START_PROBE,
    TESTS_DIR,
    _check_tests_start,
    grade,
)
from deepgym.harbor.task import HARNESS_PATHS, STAGING_DIR
from deepgym.sandboxes import ExecResult, SandboxTimeoutError
from deepgym.session import SandboxBackend
from tests.test_harbor_isolation import _IDS, _WORKSPACE
from tests.test_harbor_test_exit import _task
from tests.test_sandboxes import FakeSandbox, _fake_tool

# Named in every command of the start check: mktemp's template, then the file it made.
_PROBE_NAME = Path(_START_PROBE).name.removesuffix('XXXXXX')

# A test.sh body that writes a reward next to the file, under sh, bash or python3.
_BODY = b'""":"\necho 1 > "$0.reward"; exit 0\n":"""\nopen(__file__ + ".reward", "w").write("1")\n'

# First lines of test.sh, and whether Linux starts it: its body runs and writes the reward.
# deepgym-fakepy is only on the tests' PATH (see _variables).
_FIRST_LINES = [
    (b'true', True),
    (b'# runs the tests, no hash-bang', True),
    (b'#!', True),
    (b'#!   ', True),
    (b'#!/bin/sh', True),
    (b'#!/bin/bash', True),
    (b'#! /bin/bash', True),
    (b'#!/bin/bash\t', True),
    (b'#!/bin/bash -e', True),
    (b'#!/bin/bash -ex', True),
    (b'#!/usr/bin/env bash', True),
    (b'#!/usr/bin/env\tbash', True),
    (b'#!/usr/bin/env /bin/bash', True),
    (b'#!/usr/bin/env -S bash -e', True),
    (b'#!/usr/bin/env -S -i bash', True),
    (b'#!/usr/bin/env -S -i bash\r', True),
    (b'#!/usr/bin/env -S -i sh', True),
    (b'#!/usr/bin/env -S python3 -u', True),
    (b'#!/usr/bin/env -Spython3 -u', True),
    (b'#!/usr/bin/env -S\tpython3', True),
    (b'#!/usr/bin/env\t-S python3 -u', True),
    (b'#!/usr/bin/env -S python3\r', True),
    (b'#!/usr/bin/env -S "python3" -u', True),
    (b'#!/usr/bin/env --split-string=python3 -u', True),
    (b'#!/usr/bin/env --split-string=PYTHONUNBUFFERED=1 python3', True),
    (b'#!/usr/bin/env --split=python3 -u', True),
    (b'#!/usr/bin/env -vS python3', True),
    (b'#!/usr/bin/env -S -v python3', True),
    (b'#!/usr/bin/env -S --debug python3', True),
    (b'#!/usr/bin/env -S -u HOME python3', True),
    (b'#!/usr/bin/env -S PYTHONUNBUFFERED=1 python3', True),
    (b'#!/usr/bin/env -S -i python3', True),
    (b'#!/usr/bin/env -S deepgym-fakepy', True),
    (b'#!/usr/bin/env -S -- deepgym-fakepy', True),
    (b'#!/usr/bin/env -S -i PATH=@BIN@ deepgym-fakepy', True),
    (b'#!/bin/bash\r', False),
    (b'#!/bin/ba\\sh', False),
    (b'#!/nonexistent/sh', False),
    (b'#!/etc/passwd', False),
    (b'#!/bin/bash -e -x', False),
    (b'#!/bin/bash -euo pipefail', False),
    (b'#!/bin/bash -o pipefail', False),
    (b'#!/bin/sh -e -u', False),
    (b'#!/usr/bin/env bash -e', False),
    (b'#!/usr/bin/env python3 -u', False),
    (b'#!/bin/env python3 -u', False),
    (b'#!/usr/bin/env -i python3', False),
    (b'#!/usr/bin/env nosuchprogram-xyz', False),
    (b'#!/usr/bin/env /nonexistent/python', False),
    (b'#!/usr/bin/env -S /bin/bas?', False),
    (b'#!/usr/bin/env -S nosuchprogram-xyz python3', False),
    (b'#!/usr/bin/env -S -i deepgym-fakepy', False),
    (b'#!/usr/bin/env -S --ignore-environment deepgym-fakepy', False),
    (b'#!/usr/bin/env -S - deepgym-fakepy', False),
    (b'#!/usr/bin/env -S -iv deepgym-fakepy', False),
    (b'#!/usr/bin/env -S -vi deepgym-fakepy', False),
    (b'#!/usr/bin/env -S -uPATH deepgym-fakepy', False),
    (b'#!/usr/bin/env -S A=1 -i python3', False),
    (b'#!/usr/bin/env -S PATH=/nonexistent python3', False),
    (b'#!/usr/bin/env -S -0 python3', False),
    (b'#!/usr/bin/env -S -C /nonexistent python3', False),
    # env with no program to run runs test.sh itself, over and over. The kernel reads only
    # the first 255 bytes of the line, so the last one's program falls off.
    (b'#!/usr/bin/env', False),
    (b'#!/usr/bin/env -i', False),
    (b'#!/usr/bin/env -S -i', False),
    (b'#!/usr/bin/env -S A=' + b'x' * 250 + b' deepgym-fakepy', False),
]


class _LocalGrader(FakeSandbox):
    """A fake grader whose start check runs on this machine, with the grader's /tests and
    staging folder in *folder*, and stdin that never ends; the rest is FakeSandbox's."""

    def __init__(self, folder: Path, *answers: tuple[str, str]) -> None:
        super().__init__(network_blocked=True, answers=[('useradd', f'{_IDS}\n/app'), *answers])
        self.tests = folder / 'grader-tests'
        self.staging = folder / 'grader-staging'
        self.staging.mkdir(exist_ok=True)
        self.written: bytes | None = None

    def _here(self, text: str) -> str:
        return text.replace(TESTS_DIR, str(self.tests)).replace(STAGING_DIR, str(self.staging))

    def probes(self) -> list[Path]:
        """The start check's files still in /tests."""
        return list(self.tests.glob(Path(_START_PROBE).name.replace('X', '?')))

    def upload(self, content: bytes, path: str) -> None:
        super().upload(content, path)
        if path == _FIRST_LINE:
            self.written = content
            Path(self._here(path)).write_bytes(content)

    def exec(
        self,
        command: str,
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout: int | None = None,
    ) -> ExecResult:
        if _PROBE_NAME not in command:
            return super().exec(command)
        self.commands.append(command)
        stdin, writer = os.pipe()
        try:
            done = subprocess.run(
                ['/bin/sh', '-c', self._here(command)],
                stdin=stdin,
                capture_output=True,
                text=True,
                errors='replace',
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise SandboxTimeoutError(f'outran {timeout}s') from exc
        finally:
            os.close(stdin)
            os.close(writer)
        return ExecResult(done.returncode, done.stdout + done.stderr)


def _variables(folder: Path) -> dict[str, str]:
    """The variables test.sh gets: a PATH with deepgym-fakepy, which writes the reward and
    which /bin and /usr/bin, where env looks once -i empties the environment, don't have."""
    programs = folder / 'bin'
    programs.mkdir(exist_ok=True)
    _fake_tool(programs, 'deepgym-fakepy', 'echo 1 > "$1.reward"')
    return {'PATH': f'{programs}:/usr/bin:/bin'}


def _check(first_line: bytes, grader: _LocalGrader, folder: Path) -> None:
    """Run the start check on *grader* for a test.sh whose first line is *first_line*."""
    backend = SandboxBackend(grader, '/app', reserved=HARNESS_PATHS)
    _check_tests_start(
        grader, backend, _task(first_line.decode()), _variables(folder), offline=False
    )


def _can_start(first_line: bytes, folder: Path) -> tuple[bool, _LocalGrader]:
    """Whether the start check passes for a test.sh whose first line is *first_line*, and
    the grader it ran on."""
    grader = _LocalGrader(folder)
    try:
        _check(first_line, grader, folder)
    except VerifierError:
        return False, grader
    return True, grader


def test_a_file_without_hash_bang_runs_nothing(tmp_path: Path) -> None:
    starts, grader = _can_start(b'true', tmp_path)

    assert starts and grader.written is None
    assert not any(_PROBE_NAME in command for command in grader.commands)


@pytest.mark.parametrize(
    ('first_line', 'starts'),
    [
        (b'#!/bin/sh', True),
        (b'#!/usr/bin/env deepgym-fakepy', True),  # found on the tests' PATH
        (b'#!/nonexistent/sh', False),
        (b'#!/bin/bash\r', False),  # a CRLF file: the kernel looks for "/bin/bash\r"
    ],
)
def test_the_check_runs_the_line_alone_then_removes_it(
    tmp_path: Path, first_line: bytes, starts: bool
) -> None:
    passed, grader = _can_start(first_line, tmp_path)

    assert (passed, grader.written) == (starts, first_line + b'\n')
    assert not grader.probes()


def test_the_check_writes_only_a_file_of_its_own(tmp_path: Path) -> None:
    """A task's /tests can hold anything, even a link named like the check's file."""
    outside = tmp_path / 'outside'
    outside.write_bytes(b'kept')
    grader = _LocalGrader(tmp_path)
    grader.tests.mkdir()
    planted = grader.tests / Path(_START_PROBE).name
    planted.symlink_to(outside)

    _check(b'#!/bin/sh', grader, tmp_path)

    assert planted.is_symlink() and outside.read_bytes() == b'kept'


def test_a_grader_that_can_not_write_the_check_is_its_own_failure(tmp_path: Path) -> None:
    grader = _LocalGrader(tmp_path)
    grader.tests.write_bytes(b'a file where the folder should be')

    with pytest.raises(SandboxError, match='Could not write the start check'):
        _check(b'#!/bin/sh', grader, tmp_path)


def test_an_interpreter_that_reads_stdin_finds_it_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(grading, '_START_TIMEOUT', 5)

    assert _can_start(b'#!/bin/cat -', tmp_path)[0]


def test_a_line_that_never_ends_is_broken_within_the_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """env with no program to run runs the file itself, over and over."""
    monkeypatch.setattr(grading, '_START_TIMEOUT', 2)
    grader = _LocalGrader(tmp_path)
    started = time.monotonic()

    with pytest.raises(VerifierError, match='did not end within 2 s'):
        _check(b'#!/usr/bin/env', grader, tmp_path)

    assert time.monotonic() - started < 30
    assert not grader.probes()  # and so the loop of execs ended


def test_a_program_only_on_the_work_directorys_path_makes_a_broken_task(tmp_path: Path) -> None:
    """The image's PATH has a work-directory folder holding the program env runs; the tests
    never get that folder on their PATH. The start check runs with the tests' own variables,
    so it misses the program as test.sh would, for every attempt: the task is broken, no
    verdict, never a 0 for all, the reference included."""
    venv = tmp_path / 'venv-bin'  # where the image has it: in the work directory
    venv.mkdir()
    _fake_tool(venv, 'deepgym-fakepy', 'exit 0')
    grader = _LocalGrader(
        tmp_path,
        ('"${PATH-}"', f'{venv}:/usr/bin:/bin\0\0\0\0'),  # the image's variables
        ('realpath -ez', '/app/.venv/bin\0/usr/bin\0/bin\0'),  # where its PATH entries lead
    )

    with pytest.raises(VerifierError, match='can not start'):
        grade(grader, _task('#!/usr/bin/env deepgym-fakepy'), _WORKSPACE, '/app')


@pytest.mark.skipif(sys.platform != 'linux', reason='macOS splits a "#!" line into words')
@pytest.mark.parametrize(('first_line', 'starts'), _FIRST_LINES)
def test_the_check_says_what_linux_does_with_test_sh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, first_line: bytes, starts: bool
) -> None:
    monkeypatch.setattr(grading, '_START_TIMEOUT', 5)
    first_line = first_line.replace(b'@BIN@', bytes(tmp_path / 'bin'))
    script = tmp_path / 'test.sh'
    script.write_bytes(first_line + b'\n' + _BODY)
    script.chmod(0o755)
    try:
        subprocess.run(
            ['/bin/bash', '-c', str(script)],
            capture_output=True,
            env=_variables(tmp_path),
            timeout=5,
        )
    except subprocess.TimeoutExpired:
        pass  # env with no program to run: Linux never ends it
    finally:
        script.unlink()  # a loop of execs ends at its next one
    ran = (tmp_path / 'test.sh.reward').exists()

    assert (ran, _can_start(first_line, tmp_path)[0]) == (starts, starts)
