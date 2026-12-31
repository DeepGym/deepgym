"""A stand-in for an E2B account, which runs only so many sandboxes at once."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from concurrent.futures import Future

import pytest

from deepgym.exceptions import SandboxUnreachableError
from deepgym.sandboxes import ExecResult, places
from tests.test_sandboxes import _USERS, FakeSandbox


def until(is_so: Callable[[], object]) -> None:
    """Wait until something *is_so*."""
    end = time.monotonic() + 30
    while not is_so():
        assert time.monotonic() < end
        time.sleep(0.005)


def begun(work: Callable[[], object]) -> Future:
    """What *work* gives, which goes on in a thread that no test has to wait for."""
    future = Future()

    def run() -> None:
        try:
            future.set_result(work())
        except Exception as exc:
            future.set_exception(exc)

    threading.Thread(target=run, daemon=True).start()
    return future


def refusal(limit: int | None) -> SandboxUnreachableError:
    """What DeepGym makes of the error of E2B's SDK: the account is full, or, without a *limit*, it
    asked too often in one second."""
    said = '429: Rate limit exceeded, please try again later.'
    if limit is not None:
        said += f' - you have reached the maximum number of concurrent E2B sandboxes ({limit}). '
        said += "If you need more, please visit 'https://e2b.dev/docs/billing'"
    error = SandboxUnreachableError(f'E2B failed: {said}')
    error.__cause__ = type('RateLimitException', (Exception,), {'status_code': 429})(said)
    return error


class Account:
    """One with ten places."""

    def __init__(self) -> None:
        self.limit = 10
        self.running = self.refused = 0
        self.first_refuses = 0
        """How many it refuses before a verifier runs in any."""
        self.plan: list[Exception] = []
        """What it answers first."""
        self._lock = threading.Lock()

    def start(self, *_: object, **__: object) -> FakeSandbox:
        return self.host(Box(self))

    def host(self, box: FakeSandbox) -> FakeSandbox:
        """Give *box* a place until it is deleted."""
        time.sleep(0.02)  # so that those who ask at once are all on their way
        with self._lock:
            if self.plan:
                raise self.plan.pop(0)
            if self.running >= self.limit:
                self.refused += 1
                raise refusal(self.limit)
            self.running += 1
        delete = box.delete

        def gives_it_back() -> None:
            self.running -= not box.deleted
            delete()
            places.E2B_SANDBOXES.ended(box)

        box.delete = gives_it_back
        return box


class Box(FakeSandbox):
    """One whose verifiers give 1."""

    def __init__(self, account: Account) -> None:
        judge = ('useradd', '0 999 987 /usr/bin/python3 0 -cap_0')
        passes = ('DEEPGYM_LIMIT', '{"score": 1.0, "passed": true}')
        super().__init__(True, answers=[('/.told', _USERS[1]), judge, passes])
        self._account = account

    def exec(self, command: str, **options: object) -> ExecResult:
        if 'DEEPGYM_LIMIT' in command:
            until(lambda: self._account.refused >= self._account.first_refuses)
        return super().exec(command, **options)


@pytest.fixture(name='account')
def e2b_account(monkeypatch: pytest.MonkeyPatch) -> Account:
    """Put an :class:`Account` in E2B's place."""
    account, line = Account(), places.Places('runs', 'sandboxes')
    monkeypatch.setattr(places, 'E2B_SANDBOXES', line)
    monkeypatch.setattr('deepgym.sandboxes.E2B_SANDBOXES', line)
    monkeypatch.setattr('deepgym.sandboxes.sandbox_class', lambda name: account.start)
    monkeypatch.setattr('deepgym.core.check_provider', lambda provider: None)
    return account
