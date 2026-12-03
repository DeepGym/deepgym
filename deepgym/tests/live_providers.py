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


def needs_live(provider: str) -> pytest.MarkDecorator:
    """The mark that skips a test unless this run names *provider*."""
    reason = f'{provider} live tests run when DEEPGYM_LIVE_PROVIDERS names {provider}'
    return pytest.mark.skipif(not live(provider), reason=reason)
