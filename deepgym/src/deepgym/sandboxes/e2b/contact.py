"""E2B's news of a command in a sandbox, and what is measured while none comes.

E2B's API calls a sandbox running as long as its machine is up, also while E2B's daemon in it
gives no answer, or lost a command. Two measurements tell that from an outage of E2B's:

* The daemon that answers is not the one that the sandbox booted with.
* The sandbox gave no answer for :data:`UNREACHABLE_S` seconds, a fresh one then runs a command,
  and this one still answers no question.

Neither tells the sandbox from the one machine of E2B's that it runs on.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, TypeVar

from e2b import (
    CommandExitException,
    FileNotFoundException,
    NotFoundException,
    SandboxException,
    SandboxNotFoundException,
    SandboxNotRunningException,
)

from deepgym.exceptions import OverdueError, SandboxUnresponsiveError, is_infrastructure_failure

if TYPE_CHECKING:
    from e2b import Sandbox as E2BClient

UNREACHABLE_S = 600
"""How long E2B may give no news of a command, while its API does not report the sandbox
stopped, before it counts as unreachable: far past the 30 s a 502 from E2B's front end asks."""

QUESTION_S = 15
"""How long E2B may take to answer a question, which is asked again then. E2B holds the exit code of
a command that ended for 30 s only."""

REQUEST_S = 60
"""How long it may take for any other request to a sandbox, as the SDK allows it."""

NO_START_FILES = {'POSIXLY_CORRECT': '1'}
"""Set for each command of DeepGym's. E2B starts it in a login shell, and with this variable bash
reads none of the image's start files there. What they export is read once, as a sandbox starts (see
:mod:`~deepgym.sandboxes.e2b.image_env`)."""

NAME_DAEMON = 'echo "daemon $PPID"'
"""Prints the process id of E2B's daemon, the parent of each command's shell. A daemon that was
started later has another."""

# Seconds between questions to E2B about a lost command while it runs.
POLL_S = 1.0
# The longest wait between tries while E2B gives no news, well inside its 30 s exit code hold.
_BACKOFF_S = 5.0
# How long E2B's front end has to call a sandbox not found that E2B's API calls running. It does so
# while a snapshot of it is taken, by E2B's docs 4 s for each GiB of its memory. And the API calls
# a machine that stopped by itself running for minutes.
_GONE_S = 120
# Seconds the command that names the daemon may take.
_NAME_S = 10
_DAEMON = re.compile(r'^daemon (\d+)$', re.MULTILINE)
# How many questions a sandbox gets once a fresh one works. E2B can lose one.
_QUESTIONS = 3

# What the SDK raises for an answer that says nothing of a command or a file: a stream that ended
# with no end (a bare Exception), an HTTP status that it has no error of its own for, as a 403, a
# 500 or a 520 of E2B's front end, a 404, and a web page. Where one of these does say something, its
# caller reads it first. A 400 is not among them: E2B's daemon answers a command so whose work
# directory is gone, say.
_NO_NEWS = (
    Exception,
    SandboxException,
    NotFoundException,
    FileNotFoundException,
    json.JSONDecodeError,
)

_T = TypeVar('_T')


def lost_stream(exc: Exception) -> bool:
    """Return True if *exc*, raised by E2B for a command, leaves its end unknown, and E2B did not
    report the sandbox stopped: E2B timed out, the network or E2B failed, or E2B's answer says
    nothing of the command."""
    if isinstance(exc, SandboxNotRunningException):
        return False
    return is_infrastructure_failure(exc) or type(exc) in _NO_NEWS


def no_answer(exc: Exception) -> bool:
    """Return True if *exc*, raised by E2B for a question of DeepGym's, is no answer to it: a lost
    one (see :func:`lost_stream`), and any refusal, since nothing is wrong with the question."""
    if isinstance(exc, SandboxNotRunningException):
        return False
    return lost_stream(exc) or isinstance(exc, SandboxException)


def daemon_in(output: str) -> str | None:
    """The process id that :data:`NAME_DAEMON` printed in *output*, or None."""
    named = _DAEMON.search(output)
    return named[1] if named else None


class Contact:
    """E2B's news of one command in *sandbox*: when it last came, and the wait before asking again
    while none comes, which doubles up to :data:`_BACKOFF_S`.

    *works* says whether a fresh sandbox starts and runs a command, and *daemon* is the process id
    of the daemon that this one booted with. Without them, nothing is measured.
    """

    def __init__(
        self,
        client: E2BClient,
        sandbox: str,
        *,
        works: Callable[[], bool] | None,
        daemon: str | None,
    ) -> None:
        self.client, self.sandbox = client, sandbox
        self._works, self._daemon = works, daemon
        self.named: str | None = None
        """The daemon that gave the last answer (see :meth:`answers`), if the shell named it."""
        self.on_start: Callable[[], None] = lambda: None
        """Called once E2B reported the command started."""
        self.silent = False
        """Whether the sandbox was measured to give no answer at all."""
        self._gone: float | None = None  # since when it is not found

    def lost(self, exc: Exception) -> Exception | None:
        """Return the error to go on with if E2B raised *exc* for a command or a question that it
        lost (see :func:`lost_stream`), else None, also if it had its time (:class:`OverdueError`).
        It reads as E2B's failure, and so it is if E2B's front end did not find a sandbox that E2B's
        API calls running.

        Raises:
            SandboxNotRunningException: E2B's own, if its API reports the sandbox stopped, or once
                the sandbox gave no answer for :data:`_GONE_S` seconds after that.
        """
        if isinstance(exc, SandboxNotRunningException):
            self.check_running()
            self._gone = self._gone or time.monotonic()
            if time.monotonic() - self._gone >= _GONE_S:
                raise exc
            said = f"E2B's API calls the sandbox running, but: {exc}"
        elif isinstance(exc, OverdueError):
            return None
        elif is_infrastructure_failure(exc):
            return exc
        elif lost_stream(exc):
            said = f"E2B's answer says nothing of the command: {exc}"
        else:
            return None
        lost = ConnectionAbortedError(said)
        lost.__cause__ = exc
        return lost

    def lose(self, lost: Exception, what: str, since: float | None = None) -> None:
        """Note the error that E2B *lost* the command with, and *what* it did. There is no news
        *since* then, on ``time.monotonic()``'s clock, or from now on."""
        self._lost, self._what = lost, what
        self._heard, self._delay = since or time.monotonic(), POLL_S

    def ask(self, question: Callable[[], _T]) -> _T:
        """Return E2B's answer to *question*, asking again while E2B gives none."""
        while True:
            try:
                answer = question()
            except Exception as exc:
                self._unanswered(exc)
                self.wait()
            else:
                self._heard, self._delay, self._gone = time.monotonic(), POLL_S, None
                return answer

    def _unanswered(self, exc: Exception) -> None:
        """Raise *exc*, which a question raised, unless that is no answer (see :func:`no_answer`),
        or raise what :meth:`lost` does."""
        if self.lost(exc) is None and not no_answer(exc):
            raise exc

    def wait(self) -> None:
        """Wait to ask E2B again.

        Raises:
            SandboxNotRunningException: E2B's own, if E2B's API reports the sandbox stopped.
            OverdueError: Chained to the lost stream, so no verdict, once E2B has given no
                news of the command for :data:`UNREACHABLE_S` seconds.
            SandboxUnresponsiveError: In its place, if a fresh sandbox works then and this one
                still answers nothing.
        """
        self.check_running()
        if time.monotonic() - self._heard >= UNREACHABLE_S:
            said = (
                f'E2B sandbox {self.sandbox} is not reachable: {self._what}, and E2B gave no '
                f'news of the command for {UNREACHABLE_S}s'
            )
            if self._broken():
                self.silent = True
                said = f'{said}, though a fresh sandbox works'
                raise SandboxUnresponsiveError(f'{said}: {self._lost}') from self._lost
            raise OverdueError(f'{said}: {self._lost}') from self._lost
        time.sleep(self._delay)
        self._delay = min(self._delay * 2, _BACKOFF_S)

    def daemon(self) -> str | None:
        """The process id of the daemon that answers now (see :meth:`ask`), or None if the shell
        that it starts does not name it."""
        return self.ask(self._named)

    def renew(self, named: str | None) -> str | None:
        """Return the daemon that was *named* now, which is the one to compare with from here on, or
        the one so far if none was."""
        self._daemon = named or self._daemon
        return self._daemon

    def replaced(self) -> bool:
        """Whether the daemon that answers now is not the one that the sandbox booted with. One
        that was named at boot and is not any more is another too: a shell names its parent
        however busy or full its machine is."""
        return self._daemon is not None and self.daemon() != self._daemon

    def answers(self) -> bool:
        """Whether the sandbox answers now. It is asked once, which names its daemon."""
        try:
            self.named = self._named()
        except Exception:
            return False
        return True

    def _named(self) -> str | None:
        try:
            ran = self.client.commands.run(
                NAME_DAEMON, user='root', cwd='/', envs=NO_START_FILES, timeout=_NAME_S
            )
        except CommandExitException:
            return None
        return daemon_in(ran.stdout)

    def _broken(self) -> bool:
        """Whether a fresh sandbox works now, and this one, which still runs, answers none of
        :data:`_QUESTIONS` questions after that, or another daemon does."""
        if self._works is None or not self._works():
            return False
        for _ in range(_QUESTIONS):
            try:
                named = self._named()
            except Exception as exc:
                self._unanswered(exc)
                time.sleep(self._delay)
            else:
                return self._daemon is not None and named != self._daemon
        self.check_running()
        return True

    def check_running(self) -> None:
        """Raise E2B's SandboxNotRunningException if E2B's API reports the sandbox gone or not
        running. An API that gives no answer reports nothing."""
        try:
            state = self.client.get_info(request_timeout=QUESTION_S).state
        except SandboxNotFoundException as exc:
            raise SandboxNotRunningException(f'E2B reports sandbox {self.sandbox} gone') from exc
        except Exception:
            return
        if state != 'running':
            state = getattr(state, 'value', state)
            raise SandboxNotRunningException(f'E2B reports sandbox {self.sandbox} {state}')
