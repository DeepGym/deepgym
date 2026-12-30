"""What a command does once Ctrl-C has stopped it: whatever it had started ends with it."""

from __future__ import annotations

import atexit
import logging
import os
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from typing import NoReturn

from deepgym.process_groups import EXIT_INTERRUPTED, kill_running
from deepgym.sandboxes import open_now
from deepgym.worker_pool import WorkerPool, ctrl_c_does, nothing, result_of

_OWN_S = 1
"""How long the threads that ran something may take to clean up after themselves, and the last words
of a command that ends at once."""

_ONE_PRESS_S = 0.05
"""A program that started this one may pass on a Ctrl-C that the terminal has sent to both. What
comes this soon is the same one."""


def caused(error: BaseException) -> bool:
    """Whether *error* is a Ctrl-C or came after one, as that of a print whose reader it ended."""
    cause: BaseException | None = error
    while cause is not None and not isinstance(cause, KeyboardInterrupt):
        cause = cause.__context__
    return cause is not None


def end() -> NoReturn:
    """End this process, with the runs on this machine and the sandboxes that it has open. Nothing
    else is waited for, such as a model's answer. Another Ctrl-C ends it at once."""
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
            if not alone:
                # Python would wait for these threads. What it does at its end is done here instead.
                atexit._run_exitfuncs()
            _write_the_rest()
            if alone:
                sys.exit(EXIT_INTERRUPTED)
        except KeyboardInterrupt:
            # In a thread, since they wait if nobody reads on. This process does not.
            words = threading.Thread(target=_last_words, daemon=True)
            with suppress(KeyboardInterrupt):
                words.start()
                words.join(_OWN_S)
        os._exit(EXIT_INTERRUPTED)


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
    while sum(not thread.daemon for thread in threading.enumerate()) > 1:  # The main one is there.
        if time.monotonic() > until:
            return False
        time.sleep(0.01)
    return True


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
