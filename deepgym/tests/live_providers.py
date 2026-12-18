"""Which providers a test run may start a real sandbox on.

A real sandbox boots a container on this machine or costs money, so a test starts one
only on a provider the run names, e.g. DEEPGYM_LIVE_PROVIDERS=docker,daytona.
"""

import os

import pytest


def live(provider: str) -> bool:
    """Whether this run names *provider* in DEEPGYM_LIVE_PROVIDERS."""
    named = os.getenv('DEEPGYM_LIVE_PROVIDERS', '').split(',')
    return provider in {name.strip() for name in named}


def needs_live(provider: str) -> list[pytest.MarkDecorator]:
    """The marks of a test on *provider*: it skips unless this run names the provider, and it runs
    in the developer's HOME, where the provider's CLI is logged in (``developer_home``)."""
    reason = f'{provider} live tests run when DEEPGYM_LIVE_PROVIDERS names {provider}'
    return [pytest.mark.skipif(not live(provider), reason=reason), pytest.mark.developer_home]
