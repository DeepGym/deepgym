"""The copy of the host's ChatGPT login a Codex build signs in with is gone once the build
ends, however the build ends."""

import contextlib
import fcntl
import os
import shutil
import signal
import stat
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from deepgym.factory.build_store import load_builds
from deepgym.factory.builder import build
from deepgym.factory.builder_credentials import HostCredential, signed_in
from deepgym.factory.builder_process import run_cli
from tests import test_builder, test_builder_process
from tests.test_builder import _install
from tests.test_builder_chatgpt_login import _chatgpt_login, _host_login
from tests.test_builder_process import _builder_env

source = test_builder.source  # The same fixtures, bound here so pytest finds them by name.
default_stops = test_builder_process.default_stops
pytestmark = test_builder.pytestmark  # The host's CLI homes are the test's, as there.

# A git that takes its time to copy the source's history, and says when it started.
_SLOW_CLONE = """import os, sys, time
from pathlib import Path
if 'clone' in sys.argv:
    Path({marker!r}).write_text(str(os.getpid()))
    time.sleep(30)
os.execv({git!r}, ['git', *sys.argv[1:]])
"""


@pytest.fixture
def chatgpt_host(tmp_path: Path, source: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A host whose only Codex credential is a ChatGPT login, with a stand-in Codex that
    exits with code 17."""
    _install('codex', source, 'crash', tmp_path, monkeypatch)
    monkeypatch.delenv('CODEX_API_KEY')
    _host_login(tmp_path, _chatgpt_login(time.time() + 3600))


@pytest.mark.usefixtures('chatgpt_host')
def test_the_copy_is_removed_when_the_build_stops_while_the_cli_runs(
    tmp_path: Path, source: Path, monkeypatch: pytest.MonkeyPatch, builds_dir: Path
) -> None:
    """Ctrl-C, or a stop signal to a headless build, raises KeyboardInterrupt in its wait for
    the CLI."""
    modes: list[int] = []
    wait = subprocess.Popen.wait

    def interrupted(process: subprocess.Popen[str], timeout: float | None = None) -> int:
        if process.args[0] == str(tmp_path / 'codex') and not modes:
            (copy,) = builds_dir.glob('*/home/auth.json')
            modes.append(stat.S_IMODE(copy.stat().st_mode))
            raise KeyboardInterrupt
        return wait(process, timeout)

    monkeypatch.setattr(subprocess.Popen, 'wait', interrupted)

    with pytest.raises(KeyboardInterrupt) as stopped:
        build(str(source), 'codex', tmp_path / 'output', headless=True, mode='docker')

    # `stopped` keeps the traceback and its frames alive, so a copy that only went when its
    # context manager was collected would still be here.
    (record,) = load_builds(builds_dir)
    assert (modes, record.status, stopped.type) == ([0o600], 'interrupted', KeyboardInterrupt)
    assert not (builds_dir / record.id / 'home/auth.json').exists()


@pytest.mark.usefixtures('default_stops')
@pytest.mark.parametrize('stopped', ['written', 'removed'])
def test_run_cli_keeps_what_runs_with_the_cli_inside_its_stop_handling(
    tmp_path: Path, stopped: str
) -> None:
    """A stop while the copy is written or removed is held until that is done."""
    done = []

    def step(name: str) -> None:
        if name == stopped:
            signal.raise_signal(signal.SIGINT)
            signal.raise_signal(signal.SIGTERM)
        done.append(name)

    @contextlib.contextmanager
    def copy() -> Iterator[None]:
        step('written')
        try:
            yield
        finally:
            step('removed')

    argv = [sys.executable, '-c', 'pass']
    with pytest.raises(KeyboardInterrupt):
        run_cli(argv, tmp_path, dict(os.environ), headless=True, while_running=copy())

    assert done == ['written', 'removed']
    assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL


@pytest.mark.usefixtures('chatgpt_host', 'default_stops')
def test_the_copy_is_gone_before_a_stop_can_end_the_builder_where_it_stands(
    tmp_path: Path, source: Path, monkeypatch: pytest.MonkeyPatch, builds_dir: Path
) -> None:
    """Once SIGTERM is back at its default, as while the builder reads the last of what the
    CLI printed, it ends the builder at once: the copy must be gone by then."""
    copies_then: list[list[Path]] = []
    put_back = signal.signal

    def watched(number: int, handler: object) -> object:
        if number == signal.SIGTERM and handler is signal.SIG_DFL:
            copies_then.append(list(builds_dir.glob('*/home/auth.json')))
        return put_back(number, handler)

    monkeypatch.setattr(signal, 'signal', watched)

    with pytest.raises(ValueError, match='exited with code 17'):
        build(str(source), 'codex', tmp_path / 'output', headless=True, mode='docker')

    assert copies_then == [[]]


# The build command on a machine where the gate can run, for a process a test starts.
_READY = """
from deepgym import cli
from deepgym.factory import builder, host_cli
builder.check_ready = lambda agent, mode, image: ''
builder.check_node = lambda agent, binary: None
host_cli.check_cli = lambda agent, binary, source: ''
cli.main()
"""


@pytest.mark.usefixtures('chatgpt_host')
def test_a_stop_while_the_history_is_copied_leaves_no_copy(
    tmp_path: Path, source: Path, builds_dir: Path
) -> None:
    """SIGTERM before the CLI starts ends the builder before any copy is written."""
    subprocess.run(['git', 'init', '--quiet', str(source)], check=True)  # A history to copy.
    tools, cloning = tmp_path / 'bin', tmp_path / 'cloning'
    tools.mkdir()
    slow_git = _SLOW_CLONE.format(marker=str(cloning), git=shutil.which('git'))
    (tools / 'git').write_text(f'#!{sys.executable}\n{slow_git}')
    (tools / 'git').chmod(0o755)
    env = {**_builder_env(), 'PATH': f'{tools}{os.pathsep}{os.environ["PATH"]}'}
    argv = [sys.executable, '-c', _READY, 'build', str(source), '--agent', 'codex']
    argv += ['--headless', '--mode', 'docker', '--out', str(tmp_path / 'output')]
    builder = subprocess.Popen(
        argv, cwd=tools, env=env, stdout=subprocess.DEVNULL, start_new_session=True
    )
    try:
        deadline = time.monotonic() + 60
        while not cloning.exists():
            assert builder.poll() is None and time.monotonic() < deadline, 'no history copy'
            time.sleep(0.05)
        builder.send_signal(signal.SIGTERM)
        code = builder.wait(timeout=30)
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(builder.pid, signal.SIGKILL)  # The slow git it left.

    (record,) = load_builds(builds_dir)  # The build had started.
    assert (code, record.status) == (128 + signal.SIGTERM, 'interrupted')
    assert not list(builds_dir.glob('*/home/auth.json'))


def test_a_build_removes_the_copy_a_killed_build_left(
    tmp_path: Path, source: Path, monkeypatch: pytest.MonkeyPatch, builds_dir: Path
) -> None:
    """SIGKILL gives a build no chance to remove its copy. The next build removes it, but not
    the copy of a build that still runs, which holds its lock."""
    _install('codex', source, 'crash', tmp_path, monkeypatch)
    killed, running = (builds_dir / (digit * 32) for digit in 'ab')
    for build_dir in (killed, running):
        (build_dir / 'home').mkdir(parents=True)
        for name in ('auth.json', 'state.json'):
            (build_dir / 'home' / name).write_text('{}')
        build_dir.with_suffix('.lock').touch()

    with open(running.with_suffix('.lock')) as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(ValueError, match='exited with code 17'):
            build(str(source), 'codex', tmp_path / 'output', headless=True, mode='docker')

    assert not (killed / 'home/auth.json').exists()
    assert (killed / 'home/state.json').exists()  # Only the login goes.
    assert (running / 'home/auth.json').exists()


@pytest.mark.usefixtures('chatgpt_host')
def test_a_copy_its_cli_removed_ends_the_build_as_the_cli_did(tmp_path: Path, source: Path) -> None:
    """A CLI may remove its login file, as a sign-out can: the build still ends with how the
    CLI exited and the login advice."""
    (tmp_path / 'codex').write_text(
        f'#!{sys.executable}\nimport os, sys\n'
        "os.remove(os.path.join(os.environ['CODEX_HOME'], 'auth.json'))\nsys.exit(17)\n"
    )

    with pytest.raises(ValueError, match=r'code 17\. QA did not run\. It signed in with a copy'):
        build(str(source), 'codex', tmp_path / 'output', headless=True, mode='docker')


def test_a_login_file_already_in_the_home_is_left_as_it_was(tmp_path: Path) -> None:
    """A copy is only written where no file is, and only what was written is removed."""
    (tmp_path / 'auth.json').write_text('there before')
    credential = HostCredential({}, {'config.toml': '', 'auth.json': '{}'}, frozenset())

    with pytest.raises(FileExistsError), signed_in(tmp_path, credential):
        pass

    assert [path.name for path in tmp_path.iterdir()] == ['auth.json']
    assert (tmp_path / 'auth.json').read_text() == 'there before'
