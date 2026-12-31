"""What ``deepgym screen`` looks at before its first attempt: whether the agent can run the gyms,
then the options, and last what the agent needs on this machine. What no option and no key helps
against is said first."""

from __future__ import annotations

import sys
from argparse import Namespace
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from deepgym.agents.providers import signs_requests
from deepgym.cli_codex_login import codex_login
from deepgym.cli_host_login import claude_login
from deepgym.console.job_agents import (
    AGENTS,
    misfit,
    missing_key,
    missing_sdk,
    single_reply,
    unisolated,
)
from deepgym.console.schemas import CLI_AGENTS, AgentKind, ModelProvider
from deepgym.factory.builder_start import NotReadyError
from deepgym.factory.host_cli import host_cli
from deepgym.sandboxes import PROVIDERS

if TYPE_CHECKING:
    from deepgym.cli_host_login import HostRelay
    from deepgym.screen import Task

_OWN = 'the Claude Code you already have'


def host_login(provider: ModelProvider) -> HostRelay:
    """What the host's own CLI of *provider* calls its model with.

    Raises:
        ValueError: If the host has none, or the relay can't carry it.
    """
    return (claude_login if provider == 'anthropic' else codex_login)()


def own_claude_code() -> str:
    """The program of the host's own Claude Code, which can start and is signed in.

    Raises:
        NotReadyError: If it is missing, signed out or too old, or does not start.
    """
    return host_cli('claude', str(Path.cwd()))[0]


def other_agent(agent_kind: AgentKind) -> AgentKind:
    """The agent that does with the other provider's models what *agent_kind* does with its own."""
    spec, cli = AGENTS[agent_kind], agent_kind in CLI_AGENTS
    return next(
        kind
        for kind, other in AGENTS.items()
        if other.provider != spec.provider
        and other.env_kind == spec.env_kind
        and (kind in CLI_AGENTS) == cli
    )


def lacking(agent_kind: AgentKind, *, host_relay: bool) -> tuple[str | None, str | None]:
    """What *agent_kind* lacks on this host to call its model, each with what to do or None: the
    SDK, without which no attempt can run, and the key or the host's login. That one may come from
    a place not known here, so its lack is no proof. No request is sent."""
    provider = AGENTS[agent_kind].provider
    # Codex needs no SDK here. Claude Code does: its model is looked up with it, but on a login.
    needs_sdk, credential = agent_kind != 'codex', None
    if host_relay:
        try:
            login = host_login(provider)
            needs_sdk = needs_sdk and not login.billing
        except ValueError as exc:
            needs_sdk, credential = False, str(exc)  # the login still to come may need none
    else:
        credential = missing_key(provider)
    sdk = missing_sdk(provider) if needs_sdk else None
    if credential and not sdk and agent_kind not in CLI_AGENTS and signs_requests(provider):
        credential = None
    return sdk, credential


def check_fit(tasks: Mapping[str, Task], models: Mapping[str, AgentKind]) -> None:
    """Make sure that the agent of each of *models* can run each of *tasks*.

    Raises:
        ValueError: With the first gym that one can't run, and the agents that can.
    """
    for task_id, env in tasks.items():
        for kind in models.values():
            if problem := _misfit(task_id, env, kind):
                able = [other for other in AGENTS if not _misfit(task_id, env, other)]
                raise ValueError(f'{problem}. Agents that can: {", ".join(able) or "none"}')


def _misfit(name: str, env: Task, kind: AgentKind) -> str | None:
    """Why *kind* can't run the gym *name*; None when it can. Claude Code can give a gym its single
    answer, with no tool. Codex has no way to run without its shell."""
    if kind not in CLI_AGENTS or not single_reply(env, kind):
        return misfit(name, env, kind)
    if kind == 'codex':
        return f'{name} takes a single answer, and Codex cannot run without its shell'
    return None


def check_options(
    args: Namespace, tasks: Mapping[str, Task], models: Mapping[str, AgentKind]
) -> None:
    """Make sure that *args* say where to grade, and how the CLI agents get at their models in a
    sandbox. An agent that gives single answers alone runs in none.

    Raises:
        ValueError: With what is missing or does not go together.
    """
    from deepgym.cli import _guard_local_model_code

    if args.effort and args.gate:
        raise ValueError(
            '--effort and --gate do not go together: a gate asks for the highest effort'
        )
    if args.effort and 'codex' in models.values():
        raise ValueError('codex takes no --effort: its CLI picks the highest level by itself')
    if args.mode is None:
        raise ValueError(
            f'--mode is missing. It says where the answers are graded: {", ".join(PROVIDERS)} or '
            'daytona, or local with --allow-local-exec, which is this machine'
        )
    in_sandbox = any(_has_sessions(kind, tasks) for kind in models.values())
    choices = (args.allow_model_credentials, args.host_relay).count(True)
    if not in_sandbox <= choices <= bool(CLI_AGENTS & {*models.values()}):
        raise ValueError(
            'CLI agents require --allow-model-credentials or --host-relay, one of them; other '
            'agents use neither'
        )
    if in_sandbox and args.mode == 'local':
        raise ValueError('CLI agents require an isolated sandbox provider')
    for kind in models.values():
        for task_id, env in tasks.items():
            if problem := unisolated(task_id, env, kind, args.mode):
                raise ValueError(problem)
    if args.mode == 'local':
        _guard_local_model_code(args.mode, args.allow_local_exec)


def _has_sessions(kind: AgentKind, tasks: Mapping[str, Task]) -> bool:
    """Whether the CLI agent *kind* works in a sandbox at one of *tasks*."""
    return kind in CLI_AGENTS and not all(single_reply(env, kind) for env in tasks.values())


def check_machine(
    args: Namespace, tasks: Mapping[str, Task], models: Mapping[str, AgentKind]
) -> None:
    """Say on stderr what the agent of each of *models* lacks on this machine. If the first one
    can't start without it, the command ends here. Without its second model, a gate still measures
    the first."""
    for model, kind in models.items():
        first = model == args.model
        option = '--agent' if first else '--second-agent'
        stops, lacks = [], []
        if own := kind == 'claude-code' and any(single_reply(e, kind) for e in tasks.values()):
            try:
                own_claude_code()
            except NotReadyError as exc:
                stops.append(str(exc).rstrip('.'))
        if not own or _has_sessions(kind, tasks):
            relayed = kind in CLI_AGENTS and args.host_relay
            sdk, credential = lacking(kind, host_relay=relayed)
            stops += filter(None, [sdk])
            lacks += filter(None, [credential])
        if stops or lacks:
            said = '. '.join([*stops, *lacks, _instead(kind, option, own=own)])
            what = 'Error' if stops and first else 'Warning'
            can = "can't" if stops else 'may fail to'  # a key can come from a place not known here
            print(f'{what}: {option} {kind} {can} call {model}: {said}', file=sys.stderr)
            if what == 'Error':
                sys.exit(2)


def _instead(kind: AgentKind, option: str, *, own: bool) -> str:
    """What to use in place of *kind*. *own* is Claude Code on this machine."""
    if own:
        return f'With an API key, use {option} anthropic-completion'
    whose = 'an OpenAI' if AGENTS[kind].provider == 'anthropic' else 'a Claude'
    other = f'For {whose} model, use {option} {other_agent(kind)}'
    if kind == 'openai-completion':
        return f'{other}, or claude-code for {_OWN}'
    if kind == 'anthropic-completion':
        return f'For {_OWN}, use {option} claude-code. {other}'
    return other
