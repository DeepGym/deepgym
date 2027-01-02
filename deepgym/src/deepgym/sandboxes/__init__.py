"""Sandbox providers: one folder per provider, each implementing :class:`Sandbox`.

``open_sandbox('docker', image)`` starts a fresh sandbox by provider name, from the
environment's image or the provider's default. Daytona is opened by
:class:`~deepgym.core.DeepGym` itself because it needs a client and the environment's
snapshot. ``build_image`` builds a Dockerfile for Apple, Docker or E2B.
Provider SDKs are optional extras, imported only when that provider is used.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import Literal, get_args

from deepgym.exceptions import (
    DeepGymError,
    IncompatibleTaskError,
    ProviderUnavailableError,
    SandboxDiedError,
)
from deepgym.key_check import check_key
from deepgym.sandboxes import open_now
from deepgym.sandboxes.availability import UPDATE_E2B
from deepgym.sandboxes.places import E2B_SANDBOXES
from deepgym.sandboxes.protocol import (
    TRUSTED_PATH,
    ExecResult,
    Sandbox,
    SandboxImage,
    SandboxResources,
    SandboxTimeoutError,
)

Provider = Literal['apple', 'docker', 'modal', 'e2b']
PROVIDERS: tuple[Provider, ...] = ('apple', 'docker', 'modal', 'e2b')

Mode = Literal['local', 'daytona', 'auto', Provider]
"""Where a client runs answers: ``local`` is this machine, and ``auto`` is Daytona if
``DAYTONA_API_KEY`` is set, else local."""
MODES: tuple[Mode, ...] = get_args(Mode)

NO_LOCAL_HARBOR = "A Harbor task needs mode='e2b': local mode has no sandbox"
"""Why local mode refuses a Harbor task, whether its image has to be built or not. It names what
a caller of the library passes; QA words it as its own option."""

__all__ = [
    'MODES',
    'NO_LOCAL_HARBOR',
    'PROVIDERS',
    'ExecResult',
    'Mode',
    'Provider',
    'Sandbox',
    'SandboxDiedError',
    'SandboxImage',
    'SandboxTimeoutError',
    'TRUSTED_PATH',
    'build_image',
    'check_mode',
    'check_provider',
    'open_sandbox',
    'sandbox_class',
]


def sandbox_class(provider: Provider) -> type[Sandbox]:
    """Return the class that implements *provider*, imported on demand (SDKs are extras).

    Raises:
        DeepGymError: If *provider* isn't one of :data:`PROVIDERS`.
    """
    match provider:
        case 'apple':
            from deepgym.sandboxes.apple import AppleContainer

            return AppleContainer
        case 'docker':
            from deepgym.sandboxes.docker import DockerContainer

            return DockerContainer
        case 'modal':
            from deepgym.sandboxes.modal import ModalSandbox

            return ModalSandbox
        case 'e2b':
            from deepgym.sandboxes.e2b import E2BSandbox

            return E2BSandbox
    raise DeepGymError(f'Unknown sandbox provider {provider!r}; choose from {PROVIDERS}')


def open_sandbox(
    provider: Provider,
    image: str | None = None,
    egress: Sequence[str] = (),
    *,
    internet: bool = False,
    resources: SandboxResources = SandboxResources(),
) -> Sandbox:
    """Start a fresh sandbox from *provider*.

    Args:
        provider: Which provider to use.
        image: :attr:`~deepgym.models.Environment.image`, or None for the provider's default.
        egress: Hostnames the sandbox may reach over TLS on port 443, for a session whose
            CLI agent calls its model provider. Modal and E2B allow these and block
            everything else. The container CLIs take no allowlist: Apple containers always
            have a network and Docker containers never do.
        internet: Request public internet for a Harbor phase on E2B or Modal.
        resources: Minimum allocation for Modal. E2B sizes its template at build time.

    Raises:
        SandboxError: If the sandbox can't be started.
    """
    if internet and (egress or provider not in ('modal', 'e2b')):
        raise IncompatibleTaskError('Public internet needs E2B or Modal without an allowlist')
    start = sandbox_class(provider)
    if provider == 'modal' and resources != SandboxResources():
        start = partial(start, image, egress, internet=internet, resources=resources)
    elif internet:
        start = partial(start, image, internet=True)
    elif egress and provider in ('modal', 'e2b'):
        start = partial(start, image, egress)
    else:
        start = partial(start, image)
    if provider == 'e2b':
        return E2B_SANDBOXES.take(partial(open_now.opened, start))
    return open_now.opened(start)


def build_image(
    backend: str, context: Path, *, resources: SandboxResources = SandboxResources()
) -> str:
    """Build the Dockerfile in *context* for *backend*; return the image to boot.

    Args:
        backend: A client's backend (``DeepGym.backend``): a provider, 'daytona' or 'local'.
        context: The build context, holding the Dockerfile.
        resources: CPU and memory for E2B template builds.

    Raises:
        IncompatibleTaskError: If *backend* cannot build Dockerfiles.
        SandboxError: If the build fails.
    """
    if backend == 'e2b':
        from deepgym.sandboxes.e2b.images import build_context

        return build_context(context, resources)[0]
    if backend == 'local':
        raise IncompatibleTaskError(NO_LOCAL_HARBOR)
    if backend not in ('apple', 'docker'):
        raise IncompatibleTaskError(
            f"{backend} sandboxes boot registry images only: use mode='e2b', or give the task "
            'a prebuilt image'
        )
    from deepgym.sandboxes.apple import AppleContainer
    from deepgym.sandboxes.docker import DockerContainer

    return (AppleContainer if backend == 'apple' else DockerContainer).build(context)


def check_mode(mode: Mode | None) -> Mode:
    """Return *mode*, or ``auto`` for None and '', which an empty ``mode:`` in a config gives.

    Raises:
        ValueError: If it is any other word, such as ``Docker``, so that none runs as ``auto``.
    """
    if mode is None or mode == '':
        return 'auto'
    if mode not in MODES:
        raise ValueError(f'{mode!r} is not a mode. Use {", ".join(MODES[:-1])} or {MODES[-1]}.')
    return mode


def check_provider(provider: Provider) -> None:
    """Fail fast if *provider* can't be used on this machine.

    Raises:
        ProviderUnavailableError: If its CLI isn't installed or its daemon doesn't answer, if its
            SDK isn't installed or can't be imported, or if its key is broken.
    """
    if provider in ('apple', 'docker'):
        from deepgym.sandboxes.apple import AppleContainer
        from deepgym.sandboxes.docker import DockerContainer

        cls = AppleContainer if provider == 'apple' else DockerContainer
        if why := cls.problem():
            raise ProviderUnavailableError(why)
        return
    try:
        __import__(f'deepgym.sandboxes.{provider}')
    except ImportError as exc:
        missing = isinstance(exc, ModuleNotFoundError) and exc.name == provider
        if provider == 'e2b' and not missing:
            raise ProviderUnavailableError(
                f"mode='e2b' can't import the e2b package, though it is installed: {exc}. If pip "
                f'updated it, this repairs it: {UPDATE_E2B}'
            ) from exc
        desktops = (
            ", or pip install 'deepgym[e2b-desktop]' for desktops" if provider == 'e2b' else ''
        )
        raise ProviderUnavailableError(
            f"mode='{provider}' needs its SDK: pip install 'deepgym[{provider}]'{desktops}"
        ) from exc
    if provider == 'e2b':
        check_key('E2B_API_KEY', os.environ.get('E2B_API_KEY'))
        return
    from modal.config import config

    for setting in ('token_id', 'token_secret'):  # `modal token new` keeps them in a file
        name = f'MODAL_{setting.upper()}'
        where = name if name in os.environ else f"{setting} in Modal's configuration file"
        check_key(where, config.get(setting), tabs=False)
