"""Sandbox providers: one folder per provider, each implementing :class:`Sandbox`.

``open_sandbox('docker', image)`` starts a fresh sandbox by provider name, from the
environment's image or the provider's default. Daytona is opened by
:class:`~deepgym.core.DeepGym` itself because it needs a client and the environment's
snapshot. ``build_image`` builds a Dockerfile for the container CLIs (apple, docker).
Provider SDKs are optional extras, imported only when that provider is used.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from deepgym.exceptions import DeepGymError, IncompatibleTaskError, SandboxDiedError
from deepgym.sandboxes.protocol import (
    TRUSTED_PATH,
    ExecResult,
    Sandbox,
    SandboxImage,
    SandboxTimeoutError,
)

Provider = Literal['apple', 'docker', 'modal', 'e2b', 'floo']
PROVIDERS: tuple[Provider, ...] = ('apple', 'docker', 'modal', 'e2b', 'floo')

__all__ = [
    'PROVIDERS',
    'ExecResult',
    'Provider',
    'Sandbox',
    'SandboxDiedError',
    'SandboxImage',
    'SandboxTimeoutError',
    'TRUSTED_PATH',
    'build_image',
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
        case 'floo':
            from deepgym.sandboxes.floo import FlooSandbox

            return FlooSandbox
    raise DeepGymError(f'Unknown sandbox provider {provider!r}; choose from {PROVIDERS}')


def open_sandbox(
    provider: Provider, image: str | None = None, egress: Sequence[str] = ()
) -> Sandbox:
    """Start a fresh sandbox from *provider*.

    Args:
        provider: Which provider to use.
        image: :attr:`~deepgym.models.Environment.image`, or None for the provider's default.
        egress: Hostnames the sandbox may reach over TLS on port 443, for a session whose
            CLI agent calls its model provider. Modal, E2B and Floo allow these and block
            everything else. The container CLIs take no allowlist: Apple containers always
            have a network and Docker containers never do.

    Raises:
        SandboxError: If the sandbox can't be started.
    """
    if egress and provider in ('modal', 'e2b', 'floo'):
        return sandbox_class(provider)(image, egress)
    return sandbox_class(provider)(image)


def build_image(backend: str, context: Path) -> str:
    """Build the Dockerfile in *context* for *backend*; return the image to boot.

    Args:
        backend: A client's backend (``DeepGym.backend``): a provider, 'daytona' or 'local'.
        context: The build context, holding the Dockerfile.

    Raises:
        IncompatibleTaskError: If *backend* boots registry images only (everything but apple
            and docker).
        SandboxError: If the build fails.
    """
    if backend not in ('apple', 'docker'):
        raise IncompatibleTaskError(
            f'{backend} sandboxes boot registry images only; give the task a prebuilt image'
        )
    from deepgym.sandboxes.apple import AppleContainer
    from deepgym.sandboxes.docker import DockerContainer

    return (AppleContainer if backend == 'apple' else DockerContainer).build(context)


def check_provider(provider: Provider) -> None:
    """Fail fast if *provider* can't be used on this machine.

    Raises:
        DeepGymError: If its CLI isn't running or its SDK isn't installed.
    """
    if provider in ('apple', 'docker'):
        from deepgym.sandboxes.apple import AppleContainer
        from deepgym.sandboxes.docker import DockerContainer

        cls = AppleContainer if provider == 'apple' else DockerContainer
        if not cls.available():
            hint = '`container system start`' if provider == 'apple' else 'start the Docker daemon'
            raise DeepGymError(f"mode='{provider}' needs the {cls.cli} CLI running ({hint})")
        return
    try:
        __import__(f'deepgym.sandboxes.{provider}')
    except ImportError as exc:
        raise DeepGymError(
            f"mode='{provider}' needs its SDK: pip install 'deepgym[{provider}]'"
        ) from exc
