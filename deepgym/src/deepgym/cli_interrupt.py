"""What a command does once Ctrl-C or another signal has stopped it: whatever it had started ends
with it."""

from __future__ import annotations

import atexit
import logging
import os
import signal
import sys
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures.thread import _threads_queues
from contextlib import contextmanager, suppress
from types import FrameType
from typing import NoReturn

from deepgym.process_groups import kill_running
from deepgym.sandboxes import open_now
from deepgym.worker_pool import WorkerPool, ctrl_c_does, like_ctrl_c, nothing, result_of

_OWN_S = 1
"""How long the threads that ran something may take to clean up after themselves, and the last words
of a command that ends at once."""

_ONE_PRESS_S = 0.05
"""A program that started this one may pass on a Ctrl-C or a SIGTERM that was sent to both. What
comes this soon is the same one."""

_stopped: tuple[int, float] | None = None
"""The signal that has stopped this command, and when."""


@contextmanager
def stops_are_ctrl_c() -> Iterator[None]:
    """In the block, which runs a command, SIGTERM and the SIGHUP of a terminal that closes do what
    Ctrl-C does. By default each ends Python at once, and the sandboxes that it has open go on: a
    cloud one for up to a day. One that is ignored, as a hangup is under nohup, stays so."""
    global _stopped
    if threading.current_thread() is not threading.main_thread():  # No other may set a handler.
        yield
        return
    stops = [getattr(signal, name, None) for name in ('SIGTERM', 'SIGHUP')]  # Windows lacks one.
    taken = [stop for stop in stops if stop and signal.getsignal(stop) in (signal.SIG_DFL, nothing)]
    for stop in taken:
        signal.signal(stop, _stop)
    like_ctrl_c.update(taken)
    try:
        yield
    finally:
        like_ctrl_c.clear()
        for stop in taken:
            # A hangup that comes late would cut off what Python does at its end.
            late = _stopped and stop != signal.SIGTERM
            signal.signal(stop, nothing if late else signal.SIG_DFL)
        _stopped = None


def _stop(number: int, frame: FrameType | None) -> None:
    """Do what Ctrl-C does now: while a server or asyncio runs, that is theirs to say. Another
    SIGTERM is another press. Another hangup is none, however late: a shell passes on that of its
    terminal, and when the shell has ended the system sends one more."""
    global _stopped
    now = time.monotonic()
    if _stopped and (number != signal.SIGTERM or now < _stopped[1] + _ONE_PRESS_S):
        return
    _stopped = _stopped or (number, now)
    if callable(press := signal.getsignal(signal.SIGINT)):
        press(signal.SIGINT, frame)
    else:  # Ctrl-C is off, as for what a script starts in the background.
        raise KeyboardInterrupt


def exit_code() -> int:
    """What a command exits with that was stopped, as shells say it: 130 after Ctrl-C, 143 after
    SIGTERM, and 129 if its terminal closed."""
    return 128 + (_stopped[0] if _stopped else signal.SIGINT)


def _exit() -> NoReturn:
    """End this process at once, after SIGTERM or a hangup by that signal, as if nothing had taken
    it. systemd would take the exit code of a server that it stops for a failure."""
    if exit_code() != 130:
        signal.signal(_stopped[0], signal.SIG_DFL)
        os.kill(os.getpid(), _stopped[0])  # Not on the first process of a container.
    os._exit(exit_code())


def caused(error: BaseException) -> bool:
    """Whether *error* is a Ctrl-C or came after one, as that of a print whose reader it ended."""
    cause: BaseException | None = error
    while cause is not None and not isinstance(cause, KeyboardInterrupt):
        cause = cause.__context__
    return cause is not None


def end() -> NoReturn:
    """End this process, with the runs on this machine and the sandboxes that it has open. Nothing
    else is waited for, such as a model's answer. Another Ctrl-C or SIGTERM ends it at once."""
    global _stopped
    _stopped = _stopped or (signal.SIGINT, time.monotonic())
    like_ctrl_c.intersection_update({signal.SIGTERM})  # No hangup is another press.
    with open_now.none_starts():
        try:
            with ctrl_c_does(nothing), _no_log():
                boxes = len(open_now.names())
                kill_running()
                time.sleep(_ONE_PRESS_S)
            deletes = f' Deleting {boxes} sandbox{"es" if boxes > 1 else ""}.' if boxes else ''
            with _no_log():
                say_while(f'\nInterrupted.{deletes}', open_now.delete_all)
                alone = _threads_end()
            _name_the_rest()
            by_python = alone and exit_code() == 130
            if not by_python:
                # It would wait for these threads. What it does at its end is done here instead.
                atexit._run_exitfuncs()
            _write_the_rest()
            if by_python:
                sys.exit(exit_code())
        except KeyboardInterrupt:
            # In a thread, since they wait if nobody reads on. This process does not.
            words = threading.Thread(target=_last_words, daemon=True)
            with suppress(KeyboardInterrupt):
                words.start()
                words.join(_OWN_S)
        _exit()


def say_while(text: str, work: Callable[[], object]) -> None:
    """Do *work* and print *text* on stderr meanwhile, whether anybody reads that or not."""
    with WorkerPool(1) as pool:
        working = pool.submit(work)
        _say(text)
        _write_the_rest()
        result_of(working)


def _say(text: str) -> None:
    with suppress(OSError, ValueError):  # The same Ctrl-C may have ended who read it.
        print(text, file=sys.stderr, flush=True)


@contextmanager
def _no_log() -> Iterator[None]:
    """What a run says as its sandbox goes is no news now."""
    before = logging.root.manager.disable
    logging.disable()
    try:
        yield
    finally:
        logging.disable(before)


def _threads_end() -> bool:
    """Wait for the threads that Python would wait for, and return whether they have ended. It
    knows them all, also one whose start the Ctrl-C cut off, which no pool has noted."""
    until = time.monotonic() + _OWN_S
    while any(map(_is_waited_for, threading.enumerate())):
        if time.monotonic() > until:
            return False
        time.sleep(0.01)
    return True


def _is_waited_for(thread: threading.Thread) -> bool:
    """Whether Python waits for *thread* at its end. One of a pool it waits for even if that is a
    daemon, as each is that a server's thread has started."""
    mine = thread is threading.main_thread()
    return not mine and (not thread.daemon or thread in _threads_queues)


def _last_words() -> None:
    _say('\nEnded at once.')
    _name_the_rest()


def _name_the_rest() -> None:
    if boxes := open_now.names():
        _say(f'These sandboxes may still run: {", ".join(boxes)}')


def _write_the_rest() -> None:
    """Write what is printed and still held back. If that fails, it goes nowhere: Python tries again
    at its end, and then exits with a code of its own."""
    for stream in filter(None, (sys.stdout, sys.stderr)):
        try:
            stream.flush()
        except OSError:
            os.dup2(os.open(os.devnull, os.O_WRONLY), stream.fileno())
