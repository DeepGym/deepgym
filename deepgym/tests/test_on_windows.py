"""DeepGym on Windows itself, where it can't run a gym: what needs macOS or Linux says to use WSL.
These processes only lack what Python lacks there, so that they pass proves nothing for Windows, but
one that asks for something missing fails here too."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from deepgym.bwrap_help import ON_WINDOWS

# What Python's documentation says Windows lacks: the modules on library/unix.html, each constant
# and signal that it does not name for Windows, and each function whose availability is Unix alone,
# or was until Python 3.12 or 3.13.
_LIKE_WINDOWS = """
# Others choose their ways for a system here, before this one looks like Windows.
import asyncio, multiprocessing, os, pathlib, shutil, signal, socketserver, sqlite3, subprocess
import sys, sysconfig, tempfile, zoneinfo
import pydantic

ON_WINDOWS_TOO = {
    os: 'F_OK R_OK W_OK X_OK O_APPEND O_CREAT O_EXCL O_RDONLY O_RDWR O_TRUNC O_WRONLY P_NOWAIT '
    'P_NOWAITO P_WAIT SEEK_CUR SEEK_END SEEK_SET EX_OK TMP_MAX',
    signal: 'SIGABRT SIGFPE SIGILL SIGINT SIGSEGV SIGTERM SIG_DFL SIG_IGN NSIG',
}
FUNCTIONS_OF_UNIX = {
    os: 'chflags chown chroot confstr ctermid fchdir fchmod fchown fdatasync fork forkpty '
    'fpathconf fstatvfs fwalk get_blocking getegid getenvb geteuid getgid getgrouplist getgroups '
    'getloadavg getpgid getpgrp getpriority getresgid getresuid getsid getuid initgroups killpg '
    'lchflags lchmod lchown lockf login_tty mkfifo mknod nice openpty pathconf pipe2 posix_fadvise '
    'posix_fallocate posix_openpt posix_spawn posix_spawnp pread preadv pwrite pwritev readv '
    'register_at_fork sched_getaffinity sched_yield sendfile set_blocking setegid seteuid setgid '
    'setgroups setpgid setpriority setregid setresgid setresuid setreuid setsid setuid statvfs '
    'sync sysconf tcgetpgrp tcsetpgrp ttyname uname wait wait3 wait4 waitid writev',
    signal: 'alarm getitimer pause pthread_kill pthread_sigmask setitimer siginterrupt sigpending '
    'sigtimedwait sigwait sigwaitinfo',
}
for module, kept in ON_WINDOWS_TOO.items():
    for name in dir(module):
        if name.isupper() and name not in kept.split():
            delattr(module, name)
for module, functions in FUNCTIONS_OF_UNIX.items():
    for name in functions.split():
        vars(module).pop(name, None)
for name in 'fcntl grp posix pwd pty resource syslog termios tty'.split():
    sys.modules[name] = None
sys.platform, os.name, shutil.which = 'win32', 'nt', lambda *asked, **more: None
# What a Path is now, in the module that has the class: Python 3.13 keeps it in one of its own.
vars(sys.modules[pathlib.Path.__module__])['WindowsPath'] = pathlib.PosixPath
"""


def _on_windows(folder: Path, script: str, *words: str) -> tuple[int, str]:
    kept = {name: value for name, value in os.environ.items() if not name.startswith('DEEPGYM_')}
    ran = subprocess.run(
        [sys.executable, '-W', 'ignore', '-c', f'{_LIKE_WINDOWS}\n{script}', *words],
        cwd=folder,
        env={**kept, 'HOME': str(folder), 'COLUMNS': '200'},
        capture_output=True,
        text=True,
    )
    return ran.returncode, ran.stdout + ran.stderr


@pytest.fixture(name='gym', scope='module')
def new_gym(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The folder in which ``deepgym new`` made ``my_gym``, on Windows too."""
    folder = tmp_path_factory.mktemp('windows')
    code, said = _on_windows(
        folder, 'from deepgym.cli import main; main()', 'new', 'my_gym', '--kind', 'function'
    )
    assert code == 0 and 'Created my_gym' in said
    return folder


@pytest.mark.parametrize('command', ['--help', 'list', 'register ./my_gym', 'console --help'])
def test_what_runs_nothing_works(gym: Path, command: str) -> None:
    code, said = _on_windows(gym, 'from deepgym.cli import main; main()', *command.split())
    assert code == 0 and 'Traceback' not in said and said.strip()


@pytest.mark.parametrize(
    'command',
    [
        'check ./my_gym',
        'qa ./my_gym --mutants',
        'run fizzbuzz --solution x --mode local',
        'qa ./my_gym --model m --allow-local-exec',
        'build . --agent claude --headless',
        'build --repair ./my_gym --agent claude --headless',
    ],
)
def test_what_needs_macos_or_linux_says_to_use_wsl_and_nothing_untried(
    gym: Path, command: str
) -> None:
    code, said = _on_windows(gym, 'from deepgym.cli import main; main()', *command.split())
    assert code in (1, 2) and ON_WINDOWS in said
    untried = ('Traceback', 'bubblewrap', 'docker', 'UNSANDBOXED', 'fcntl')
    assert not [word for word in untried if word in said]


def test_a_multi_turn_session_says_it_too(gym: Path) -> None:
    code, said = _on_windows(
        gym,
        'from deepgym import DeepGym\n'
        'from deepgym.factory.scaffold import scaffold\n'
        'from deepgym.registry import load_environment_dir\n'
        "env = load_environment_dir(scaffold('steps', 'multi-turn', pathlib.Path('.')))\n"
        "DeepGym(mode='local').session(env)\n",
    )
    assert code == 1 and f'SandboxError: A local run needs macOS or Linux. {ON_WINDOWS}.' in said


@pytest.mark.parametrize(
    'load', ['from deepgym import AsyncDeepGym, DeepGym', 'import deepgym.console.app']
)
def test_the_library_and_the_ui_can_be_loaded(gym: Path, load: str) -> None:
    code, said = _on_windows(gym, f'{load}; print("loaded")')
    assert (code, said.strip()) == (0, 'loaded'), said


def test_the_pages_a_newcomer_reads_first_say_the_same() -> None:
    folder = Path(__file__).resolve().parents[1]
    for page in ('README.md', 'docs/start.md'):
        text = ' '.join((folder / page).read_text(encoding='utf-8').split())
        said = text.replace('[WSL][wsl]', 'WSL')
        assert 'On Windows, use WSL with Ubuntu, and follow the steps for Linux there.' in said
        wsl, steps = re.findall(r'\((https:[^)]+)\)', ON_WINDOWS)
        assert f'[wsl]: {wsl}' in text
        assert steps == 'https://github.com/DeepGym/deepgym#quickstart'
    readme = (folder / 'README.md').read_text(encoding='utf-8')
    assert '\n## Quickstart\n\nOn Windows, use ' in readme
