"""Run the authoring CLI in its own process group and kill that group once the CLI exits."""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager
from pathlib import Path

from deepgym.worker_pool import like_ctrl_c

# Once the CLI's group is dead, its output pipe closes at once. Only a process that left
# the group can hold it open; the builder stops reading after this long and says so.
_DRAIN_SECONDS = 10.0
_CLAUDE_HEADLESS = '--output-format'
"""An option that only a headless Claude Code starts with."""


def _ignoring_ttou(action: Callable[[], None]) -> None:
    """Run *action*, which may move the terminal's foreground group, without being stopped."""
    previous = signal.signal(signal.SIGTTOU, signal.SIG_IGN)
    try:
        action()
    finally:
        signal.signal(signal.SIGTTOU, previous)


def _stop_signals(headless: bool) -> list[signal.Signals]:
    """Return the signals to turn into KeyboardInterrupt while the CLI runs.

    SIGHUP, which a closed terminal sends, and for a *headless* CLI also Ctrl-C's SIGINT, which
    raises it already, SIGTERM and SIGQUIT. All but SIGINT end a process at once by default, so
    that no ``finally`` runs. In a command, so is each that ends it as Ctrl-C does. One that is
    ignored, as a hangup is under nohup, or that the caller handles is left as it is. Only the
    main thread may set a handler, so off it there are none.
    """
    if threading.current_thread() is not threading.main_thread():
        return []
    defaults = {signal.SIGHUP: signal.SIG_DFL}
    if headless:
        defaults |= {
            signal.SIGINT: signal.default_int_handler,
            signal.SIGTERM: signal.SIG_DFL,
            signal.SIGQUIT: signal.SIG_DFL,
        }
    ends = [stop for stop, default in defaults.items() if signal.getsignal(stop) is default]
    return [*ends, *like_ctrl_c]


def left_cli(home: Path) -> int | None:
    """The process of a headless Claude Code whose *home* this is and whose build is gone, None if
    there is none. A build that was killed (SIGKILL) could not end it, and it works on alone. Its
    settings name a file in that home (see
    :func:`~deepgym.factory.builder_reads.unreadable_paths`)."""
    own = f'/{home.parent.name}/{home.name}/'
    commands = (pid for pid, args in _running() if _CLAUDE_HEADLESS in args and own in args)
    return next(commands, None)


def _running() -> Iterator[tuple[int, str]]:
    """The number of each process that runs here, with its command line."""
    if os.path.exists('/proc/self/cmdline'):  # On Linux, where many images have no ps.
        with contextlib.suppress(OSError):  # A sandbox may refuse to list them.
            for pid in filter(str.isdecimal, os.listdir('/proc')):
                with contextlib.suppress(OSError):  # It has just ended.
                    yield int(pid), Path('/proc', pid, 'cmdline').read_text('utf-8', 'replace')
        return
    argv = ['ps', '-axww', '-o', 'pid=,args=']
    with contextlib.suppress(OSError):  # PATH may lack ps.
        listed = subprocess.run(argv, capture_output=True, encoding='utf-8', errors='replace')
        for line in listed.stdout.splitlines():
            pid, _, args = line.strip().partition(' ')
            yield int(pid), args


def run_cli(
    argv: list[str],
    cwd: Path,
    env: dict[str, str],
    *,
    headless: bool,
    on_line: Callable[[str], None] | None = None,
    while_running: AbstractContextManager[object] = contextlib.nullcontext(),
) -> subprocess.CompletedProcess[str]:
    """Run *argv* as a new process group and kill that group once the CLI itself exits.

    Each line a headless CLI prints on stdout goes to *on_line* as it arrives, and each on stderr
    to the builder's. It gets a pipe for that one too. With a stderr that nobody reads any more
    Codex 0.180.0 ends, and at a terminal Claude Code says ``ctrl+c to exit now`` while it waits for
    a command that it left running: here Ctrl-C ends the whole build.
    *while_running* is entered just before the CLI starts and left once its group is dead,
    while the stop signals below are taken: none of them ends the builder at once in between.

    A headless CLI gets its own session and its stdout is captured. An interactive one keeps
    the terminal: its group becomes the foreground group, as a shell would make it, and the
    builder takes the terminal back afterwards. A process the CLI left running in its group
    is killed before QA starts. Claude Code and Codex start each shell command in a group of
    its own, so a command still running then survives and can write to the workspace. QA
    reads the delivered copy, which no agent command can write.
    """
    if os.name != 'posix':
        raise ValueError('Building needs POSIX process groups to stop the CLI it starts')
    import termios  # Windows has none.

    terminal = modes = None
    if not headless and os.isatty(0) and os.tcgetpgrp(0) == os.getpgrp():
        terminal, modes = 0, termios.tcgetattr(0)

    def own_group() -> None:  # Runs in the child before exec.
        os.setpgrp()
        if terminal is not None:
            _ignoring_ttou(lambda: os.tcsetpgrp(terminal, os.getpgrp()))

    # A headless CLI has a session of its own and hears nothing the builder is sent, so
    # Ctrl-C and the signals that would end the builder at once end the wait below. They raise
    # KeyboardInterrupt only once the group is dead: a second one would cut the kill short, and
    # bash sends a stopped build two when its terminal is closed. An interactive CLI holds the
    # terminal, so it hears Ctrl-C itself, and killing it there would leave the terminal in its
    # modes: that builder takes only the hangup that says the terminal is gone. In a command, which
    # has its previews' sandboxes to delete, it takes SIGTERM too and puts the modes back.
    stops = _stop_signals(headless)
    previous = {stop: signal.getsignal(stop) for stop in stops}
    held: list[int] = []
    for stop in stops:
        signal.signal(stop, lambda number, _frame: held.append(number))
    try:
        with while_running:
            process = subprocess.Popen(
                argv,
                cwd=cwd,
                env=env,
                stdin=subprocess.DEVNULL if headless else None,
                stdout=subprocess.PIPE if headless else None,
                stderr=subprocess.PIPE if headless else None,
                encoding='utf-8',
                errors='replace',
                start_new_session=headless,
                preexec_fn=None if headless else own_group,
            )
            output: list[str] = []

            def read() -> None:
                for line in process.stdout or ():
                    output.append(line)
                    if on_line is not None:
                        on_line(line)

            def pass_on() -> None:
                for line in process.stderr or ():
                    with contextlib.suppress(OSError, ValueError):  # Nobody reads it any more.
                        print(line, end='', file=sys.stderr, flush=True)

            reader = threading.Thread(target=read, daemon=True)
            passer = threading.Thread(target=pass_on, daemon=True)
            reader.start()
            passer.start()
            try:
                # The system may give a signal to another thread, as it does if the builder stood
                # still. Python handles it in this one, but not before this one goes on.
                while process.poll() is None and not held:
                    time.sleep(0.1)
            finally:
                # The kernel keeps a group's id from new processes while any member lives, and
                # gives out ids in sequence, so the kill reaches only processes the CLI left.
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(process.pid, signal.SIGKILL)
                code = process.wait()  # Reaps the CLI if an interrupt cut the first wait short.
                if terminal is not None:
                    with contextlib.suppress(OSError, termios.error):  # It was closed.
                        _ignoring_ttou(lambda: os.tcsetpgrp(terminal, os.getpgrp()))
                        if held:
                            termios.tcsetattr(terminal, termios.TCSANOW, modes)
    finally:
        for stop, handler in previous.items():
            signal.signal(stop, handler)
    if held:
        if callable(does := previous[held[0]]):
            does(held[0], None)  # It raises the same, and a command then knows which one it was.
        raise KeyboardInterrupt
    # Killing the group closes every copy of stdout but one a process outside it holds.
    passer.join(_DRAIN_SECONDS)
    reader.join(_DRAIN_SECONDS)
    if reader.is_alive():
        print(
            f'A process outside the CLI still held its output {_DRAIN_SECONDS:g} s after the CLI '
            'exited. The trace ends there.',
            file=sys.stderr,
        )
    return subprocess.CompletedProcess(argv, code, ''.join(output) if headless else None)
