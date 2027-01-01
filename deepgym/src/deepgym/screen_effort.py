"""What Anthropic says of a model before a screen asks it: its effort levels and its most output.
And how a screen ends that names a level for a model of OpenAI's without any."""

from __future__ import annotations

from argparse import Namespace
from collections.abc import Collection, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, get_args

from deepgym.agents.providers import SDK_RETRIES, AnthropicEffort, anthropic_client, api_error
from deepgym.cli_host_login import trusted_context
from deepgym.console.job_agents import AGENTS
from deepgym.console.schemas import CLI_AGENTS, AgentKind
from deepgym.screen_ready import host_login, works_here

if TYPE_CHECKING:
    from anthropic import Anthropic

    from deepgym.cli_host_login import HostRelay
    from deepgym.screen import Task


LOOK_S = 10
"""How long a screen waits for a word of Anthropic's before its first attempt, and a job each time
that it looks its model up. Then both go on without the answer: an attempt of the screen asks again,
with the patience that it has for its model."""


class NoEffortLevelsError(ValueError):
    """``--effort`` names a level for a model that has none."""

    def __init__(self, model: str) -> None:
        super().__init__(f'{model} has no effort levels. Leave --effort out')


@contextmanager
def removed_without_levels(outputs: Collection[Path]) -> Iterator[None]:
    """Remove the *outputs* of a screen that ends for this reason: they hold no answer, and the
    same command without ``--effort`` has to be able to create them."""
    try:
        yield
    except NoEffortLevelsError:
        for path in outputs:
            path.unlink(missing_ok=True)
        raise


def check_effort(
    args: Namespace, tasks: Mapping[str, Task], models: Mapping[str, AgentKind]
) -> None:
    """Make sure that each of *models* has the effort level that *args* ask for, if they do, where
    Anthropic says which ones it has: to a key, and not to a login.

    Raises:
        ValueError: With the levels of the first one that lacks it.
        NoEffortLevelsError: If that one has none.
    """
    for model, kind in models.items() if args.effort else ():
        if AGENTS[kind].provider != 'anthropic':
            continue
        own = works_here(kind, tasks, args) == {True}
        try:
            relayed = own or (kind in CLI_AGENTS and args.host_relay)
            found = anthropic_limits(model, relayed, within_s=LOOK_S)
        except Exception:  # Each attempt will say what is wrong, as without a level.
            continue
        if found and args.effort not in (levels := found[1]):
            if not levels:
                raise NoEffortLevelsError(model)
            raise ValueError(f'{model} has no effort {args.effort}. It has {", ".join(levels)}')


def anthropic_limits(
    model: str, host_relay: bool = False, *, within_s: float | None = None, retries: int = 0
) -> tuple[str, list[AnthropicEffort], int, int | None] | None:
    """The own name of *model*, its effort levels from the highest on, if it has any, its most
    output, and how many tokens it may think for, None if it thinks adaptively or nothing tells.
    Anthropic requires max_tokens even when the caller sets no output limit. With
    *host_relay*, ask with the key the host's Claude Code calls the model API with
    (:func:`_as_host_claude_code`). None for a host with only a login: it carries Claude
    Code's own calls, never one of DeepGym's. With *within_s* it asks once, and *retries* times
    more, and gives up each time after so many seconds without a word."""
    if host_relay:
        relay = host_login('anthropic')
        if relay.billing:
            return None
        asking = _as_host_claude_code(relay)
    else:
        asking = anthropic_client(max_retries=SDK_RETRIES)
    from anthropic import APIError

    with asking as client:
        if within_s is not None:
            client = client.with_options(timeout=within_s, max_retries=retries)
        try:
            info = client.models.retrieve(model)
        except APIError as exc:
            raise ValueError(f'Anthropic {api_error(exc)}') from exc
    efforts = info.capabilities.effort if info.capabilities else None
    if info.max_tokens and efforts:
        levels = [each for each in reversed(get_args(AnthropicEffort)) if _takes(efforts, each)]
        if levels or efforts.supported is False:
            kinds = getattr(getattr(info.capabilities, 'thinking', None), 'types', None)
            counted = _takes(kinds, 'enabled') and not _takes(kinds, 'adaptive')
            return info.id, levels, info.max_tokens, info.max_tokens - 1 if counted else None
    raise ValueError(f'{model}: Anthropic did not declare a maximum output and effort level')


def _takes(part: object, name: str) -> bool:
    """Whether *part* of what Anthropic says of a model says that the model takes *name*."""
    return getattr(getattr(part, name, None), 'supported', False)


def _as_host_claude_code(relay: HostRelay) -> Anthropic:
    """An Anthropic client that calls the model API with the key the host's Claude Code calls it
    with, through its endpoint and network path (*relay*, from
    :func:`~deepgym.cli_host_login.claude_login`). Only a key names a workspace, as in the
    relay."""
    from anthropic import DefaultHttpxClient

    signed = {name: value.removeprefix('Bearer ') for name, value in relay.headers.items()}
    path = {'proxy': relay.proxy, 'verify': trusted_context(relay.trust), 'trust_env': False}
    options = {
        'base_url': relay.upstream,
        'api_key': signed.get('x-api-key'),
        'auth_token': signed.get('authorization'),
        'http_client': DefaultHttpxClient(**path),
        'max_retries': SDK_RETRIES,
    }
    return anthropic_client(**options)
