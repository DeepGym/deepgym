"""Sandbox providers that fail. Their clients raise errors of their own classes, not of DeepGym's:
here under the names of the modules by which DeepGym knows them."""

from __future__ import annotations

import sys
import types
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest

from deepgym.core import DeepGym
from deepgym.exceptions import ProviderUnavailableError, SandboxUnreachableError
from deepgym.sandboxes.availability import provider_api
from deepgym.worker_pool import WorkerPool
from tests.test_factory import _cli

SAID = 'nothing answers at this address'
DOWN = SandboxUnreachableError(f'E2B failed: {SAID}')
NO_REGISTRY = ProviderUnavailableError('Failed to start container: docker: no route to its image')


def client_error(
    patch: pytest.MonkeyPatch, module: str, name: str, said: str = f'{SAID}\nmore about it'
) -> Exception:
    """An error of the class *name* of a client's *module*, that says *said*."""
    kind = type(name, (Exception,), {'__module__': module})
    patch.setitem(sys.modules, module, types.SimpleNamespace(**{name: kind}))
    return kind(said)


CLIENTS: dict[str, Callable[[pytest.MonkeyPatch], Exception]] = {
    'e2b, a dead address': lambda patch: httpx.ConnectError(f'{SAID}\nmore about it'),
    'e2b, a refused key': lambda patch: client_error(
        patch, 'e2b.exceptions', 'AuthenticationException'
    ),
    'e2b, a busy service': lambda patch: client_error(
        patch, 'e2b.exceptions', 'ServiceBusyException'
    ),
    # A plain sandbox is refused so too.
    'e2b, a blocked account': lambda patch: client_error(
        patch, 'e2b.exceptions', 'SandboxException', f'403: {SAID}'
    ),
    'modal, a dead address': lambda patch: client_error(
        patch, 'modal.exception', 'ConnectionError'
    ),
    'modal, a refused key': lambda patch: client_error(patch, 'modal.exception', 'AuthError'),
    'modal, a lost connection': lambda patch: client_error(
        patch, 'grpclib.exceptions', 'StreamTerminatedError'
    ),
}
"""What the clients raise for every environment, by provider and case."""


class Refusing:
    """What stands in for the classes of the providers' sandboxes: each request for one ends with
    *error*. It counts them."""

    def __init__(self, error: Exception) -> None:
        self.error, self.asked = error, 0

    def of(self, name: str) -> Callable[..., None]:
        """The class of the provider *name*."""

        def refuse(*args: object, **kwargs: object) -> None:
            self.asked += 1
            with provider_api(name):
                raise self.error

        return refuse


def no_sandbox(patch: pytest.MonkeyPatch, error: Exception) -> Refusing:
    """Have each provider answer *error* to each request for a sandbox."""
    patch.setattr('deepgym.qa.outage._PAUSE_S', 0)
    provider = Refusing(error)
    patch.setattr('deepgym.core.check_provider', lambda name: None)
    patch.setattr('deepgym.core.sandbox_class', provider.of)
    patch.setattr('deepgym.sandboxes.sandbox_class', provider.of)
    return provider


class Provider:
    """A provider that judges each run on this machine, until it fails."""

    def __init__(self) -> None:
        self.fails: Exception | None = None
        """What every request for a sandbox ends with, a plain one's too."""
        self.after = 0
        """How many requests it still answers before."""
        self.loses: set[int] = set()
        """Which requests it loses while it works, by their number, and how those end."""
        self.loses_with: Exception = DOWN
        self.gyms: dict[str, list[Exception]] = {}
        """What the next runs of a gym end with, by its name, while the provider works."""
        self.requests = self.asked = 0
        """How many runs asked for a sandbox, and how often QA asked whether it works."""

    def give(self, gym: str) -> None:
        """Raise if a run of *gym* gets no sandbox."""
        self.requests += 1
        if self.fails and self.after <= 0:
            raise self.fails
        self.after -= 1
        if self.requests in self.loses:
            raise self.loses_with
        if self.gyms.get(gym):
            raise self.gyms[gym].pop(0)

    def try_plain(self) -> None:
        """Raise if no gym gets a sandbox."""
        self.asked += 1
        if self.fails and self.after <= 0:
            raise self.fails


def ask_provider(patch: pytest.MonkeyPatch, works: bool) -> None:
    """Have the local client ask a provider, which *works* or not."""

    def answer(dg: DeepGym, env: object) -> None:
        if not works:
            raise DOWN

    patch.setattr('deepgym.qa.outage._PAUSE_S', 0)
    patch.setattr(DeepGym, 'backend', property(lambda dg: 'docker'))
    patch.setattr(DeepGym, 'try_provider', answer)


@pytest.fixture(name='provider')
def provider_fixture(monkeypatch: pytest.MonkeyPatch) -> Provider:
    """What ``--mode local`` runs on."""
    provider = Provider()
    monkeypatch.setattr('deepgym.qa.outage._PAUSE_S', 0)
    # A batch has one run after the other, so that they ask the provider in their order.
    for module in ('core', 'qa.outage'):
        monkeypatch.setattr(f'deepgym.{module}.WorkerPool', lambda max_workers: WorkerPool(1))
    for name in ('run', 'session'):
        real = getattr(DeepGym, name)

        def ask(
            dg: DeepGym,
            env: object,
            *args: object,
            real: Callable[..., object] = real,
            **options: object,
        ) -> object:
            provider.give(env.name)
            return real(dg, env, *args, **options)

        monkeypatch.setattr(DeepGym, name, ask)
    monkeypatch.setattr(DeepGym, 'backend', property(lambda dg: 'docker'))
    monkeypatch.setattr(DeepGym, 'try_provider', lambda dg, env: provider.try_plain())
    return provider


@pytest.fixture(name='reports', autouse=True)
def reports_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The folder that the command saves its reports in."""
    folder = tmp_path / 'reports'
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(folder))
    return folder


def qa(*args: str | Path) -> int:
    """The exit code of ``deepgym qa`` on *args*, with one run of each reference."""
    return _cli('qa', *map(str, args), '--mode', 'local', '--reruns', '0')
