"""The agent kinds a job can run: what each fits, whether it can run here, how to start it.

Every harness runs at its defaults, which never cap the model: maximum output and effort,
and no turn, time or spend limit but the ones the job sets. A model behind an API is asked for the
most that it takes itself, which can be another effort or output than the default
(:class:`~deepgym.console.job_maximum.JobMaximum`). CLI agents alone get a deadline, the job's
``max_seconds``.
"""

from __future__ import annotations

import importlib.util
import os
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any, TypeGuard

from pydantic import BaseModel, ConfigDict

from deepgym.agents import (
    Agent,
    AnthropicComputerAgent,
    AnthropicToolAgent,
    ClaudeCodeAgent,
    CodexAgent,
    OpenAIComputerAgent,
    OpenAIToolAgent,
    TokenPrices,
)
from deepgym.agents.completion import Reply, anthropic_reply, openai_reply
from deepgym.agents.providers import OpenAIMaximum
from deepgym.agents.tool_episode import tool_specs
from deepgym.console.schemas import (
    AGENT_LIMITS,
    CLI_AGENTS,
    AgentKind,
    AgentOption,
    EnvKind,
    JobCreate,
    ModelProvider,
    ProviderStatus,
)
from deepgym.exceptions import IncompatibleTaskError
from deepgym.harbor import HarborEnvironment
from deepgym.models import Environment, MultiTurnEnvironment
from deepgym.sandboxes import PROVIDERS

if TYPE_CHECKING:
    from deepgym.console.job_maximum import JobMaximum


class AgentSpec(BaseModel):
    """What an agent kind is: its name, model provider and the environments it drives."""

    model_config = ConfigDict(frozen=True)

    label: str
    provider: ModelProvider
    env_kind: EnvKind


AGENTS: dict[AgentKind, AgentSpec] = {
    'anthropic-completion': AgentSpec(
        label='Anthropic reply', provider='anthropic', env_kind='single-turn'
    ),
    'openai-completion': AgentSpec(label='OpenAI reply', provider='openai', env_kind='single-turn'),
    'anthropic-tool': AgentSpec(
        label='Anthropic API tools', provider='anthropic', env_kind='multi-turn'
    ),
    'openai-tool': AgentSpec(label='OpenAI API tools', provider='openai', env_kind='multi-turn'),
    'claude-code': AgentSpec(label='Claude Code CLI', provider='anthropic', env_kind='multi-turn'),
    'codex': AgentSpec(label='Codex CLI', provider='openai', env_kind='multi-turn'),
    'anthropic-computer': AgentSpec(
        label='Anthropic computer use', provider='anthropic', env_kind='computer-use'
    ),
    'openai-computer': AgentSpec(
        label='OpenAI computer use', provider='openai', env_kind='computer-use'
    ),
}
API_KEYS: dict[ModelProvider, str] = {'anthropic': 'ANTHROPIC_API_KEY', 'openai': 'OPENAI_API_KEY'}
_TOOL_AGENTS = frozenset({'anthropic-tool', 'openai-tool'})


def provider_statuses() -> list[ProviderStatus]:
    """Whether each provider's API key is set in this process's environment."""
    return [
        ProviderStatus(provider=provider, env_var=var, key_set=bool(os.environ.get(var)))
        for provider, var in API_KEYS.items()
    ]


def agent_options() -> list[AgentOption]:
    """Every agent kind, the environments it fits, the limits a job can set for it and
    whether it can run here."""
    return [
        AgentOption(
            kind=kind,
            **spec.model_dump(),
            cli=kind in CLI_AGENTS,
            limits=AGENT_LIMITS[kind],
            unavailable=unavailable(kind),
        )
        for kind, spec in AGENTS.items()
    ]


def missing_key(provider: ModelProvider) -> str | None:
    """Say that the API key of *provider* is unset; None when it is set."""
    name = API_KEYS[provider]
    return None if os.environ.get(name) else f'{name} is not set'


def missing_sdk(provider: ModelProvider) -> str | None:
    """Say that the SDK of *provider* is not installed, and how to; None when it is."""
    if importlib.util.find_spec(provider) is None:
        return f'the {provider} SDK is not installed: pip install "deepgym[{provider}]"'
    return None


def unavailable(kind: AgentKind) -> str | None:
    """Why *kind* can't run here: its provider's key is unset, or the SDK an API harness
    imports is missing (a CLI agent brings its own); None when it can."""
    provider = AGENTS[kind].provider
    return missing_key(provider) or (None if kind in CLI_AGENTS else missing_sdk(provider))


def env_kind(env: Environment | MultiTurnEnvironment) -> EnvKind:
    """How an agent interacts with *env*: one reply, a session, or a session with a desktop."""
    if isinstance(env, Environment):
        return 'single-turn'
    return 'computer-use' if env.desktop else 'multi-turn'


def check_harbor_job(
    envs: Iterable[Environment | MultiTurnEnvironment],
    kind: AgentKind,
    provider: str,
    *,
    strict: bool,
    allow_model_credentials: bool,
) -> None:
    """Validate a console job or screen before submitting any attempts, so no model is
    asked for an attempt that can't be graded."""
    harbor = [env for env in envs if isinstance(env, HarborEnvironment)]
    if harbor:
        if kind in CLI_AGENTS and allow_model_credentials:
            raise IncompatibleTaskError(
                'Harbor CLI jobs require host_relay=true (--host-relay). '
                'Remove allow_model_credentials.'
            )
        HarborEnvironment.check_backend(provider, strict=strict, cli=kind in CLI_AGENTS)
    for env in harbor:
        env.check_grader_network(provider)
        env.check_lifetime(provider)


def _harbor_cli(env: Environment | MultiTurnEnvironment, kind: AgentKind) -> bool:
    return isinstance(env, HarborEnvironment) and kind in CLI_AGENTS


def single_reply(
    env: Environment | MultiTurnEnvironment, kind: AgentKind
) -> TypeGuard[Environment]:
    """A Harbor task accepts either a single Bash reply or a supervised CLI session."""
    return isinstance(env, Environment) and not _harbor_cli(env, kind)


def works_from_here(
    env: Environment | MultiTurnEnvironment, kind: AgentKind, *, inside: bool
) -> bool:
    """Whether *kind* works at *env* from this machine, which only Claude Code can: it gives the one
    answer of a gym that takes no more, and acts in a session with DeepGym's tools. *inside* is
    whether the caller chose that a CLI agent runs in the sandbox of a session."""
    if kind != 'claude-code':
        return False
    return single_reply(env, kind) or (isinstance(env, MultiTurnEnvironment) and not inside)


def misfit(
    name: str,
    env: Environment | MultiTurnEnvironment,
    kind: AgentKind,
    *,
    from_here: bool = False,
) -> str | None:
    """Why *kind* can't drive environment *name*, *from_here* or in its sandbox; None when it
    can."""
    if _harbor_cli(env, kind):
        return None
    spec = AGENTS[kind]
    actual = env_kind(env)
    if actual != spec.env_kind:
        return f'{name} is {actual}; {spec.label} runs {spec.env_kind} environments'
    if not isinstance(env, MultiTurnEnvironment):
        return None
    if from_here or kind in _TOOL_AGENTS:
        try:
            tool_specs(env)
        except ValueError as exc:
            return f'{name} has {exc}'
    elif kind in CLI_AGENTS and not env.cli_provider_egress:
        return f'{name} does not allow CLI provider egress, which {spec.label} needs'
    return None


def unisolated(
    name: str,
    env: Environment | MultiTurnEnvironment,
    kind: AgentKind,
    provider: str,
    *,
    from_here: bool = False,
) -> str | None:
    """Why *kind* must not work in the shell of environment *name* on *provider*, *from_here* or
    not: a local session has no sandbox around the commands of a model. None when it may."""
    if provider != 'local' or not (from_here or kind in _TOOL_AGENTS):
        return None
    if not isinstance(env, MultiTurnEnvironment) or env.tools:
        return None
    return (
        f'{name} lets a model run commands, and a session has no sandbox in local mode. Run it in '
        f'mode {", ".join(PROVIDERS)} or daytona'
    )


def build_agent(spec: JobCreate, maximum: JobMaximum) -> Agent:
    """The harness that drives one session of a job running a session agent, for the *maximum* of
    the job's model if DeepGym asks that one itself.

    Raises:
        ValueError: If the job's agent replies once instead of driving a session.
    """
    asks = maximum.anthropic() if spec.agent in ('anthropic-tool', 'anthropic-computer') else {}
    return session_agent(
        spec.agent,
        spec.model,
        allow_model_credentials=spec.allow_model_credentials,
        host_relay=spec.host_relay,
        prices=spec.prices,
        openai_effort=maximum.openai,
        anthropic=asks,
    )


def session_agent(
    kind: AgentKind,
    model: str,
    *,
    allow_model_credentials: bool,
    host_relay: bool = False,
    prices: TokenPrices | None = None,
    openai_effort: OpenAIMaximum,
    anthropic: Mapping[str, Any],
) -> Agent:
    """Construct a session harness for a console job or a screen.

    Args:
        kind: The agent kind.
        model: Provider model id.
        allow_model_credentials: Let a CLI agent's commands read the provider key.
        host_relay: Keep a CLI agent's model credential on the host, which forwards its calls.
        prices: The model's token rates, which price the usage and measure a spend limit.
        openai_effort: How to ask a model of OpenAI's for its highest effort: one object for all
            sessions of the job or screen, which remembers the level that the model took.
        anthropic: How DeepGym's own agents ask a model of Anthropic's: settings that they take.

    Returns:
        The harness.

    Raises:
        ValueError: If *kind* replies once instead of driving a session.
    """
    match kind:
        case 'anthropic-tool':
            return AnthropicToolAgent(model, prices=prices, **anthropic)
        case 'openai-tool':
            return OpenAIToolAgent(model, prices=prices, effort=openai_effort)
        case 'anthropic-computer':
            return AnthropicComputerAgent(model, prices=prices, **anthropic)
        case 'openai-computer':
            return OpenAIComputerAgent(model, prices=prices, effort=openai_effort)
        case 'claude-code' | 'codex':
            cli = ClaudeCodeAgent if kind == 'claude-code' else CodexAgent
            return cli(
                model=model,
                allow_model_credentials=allow_model_credentials,
                host_relay=host_relay,
                prices=prices,
            )
    raise ValueError(f'{kind} replies once; it drives no session')


def reply(spec: JobCreate, prompt: str, maximum: JobMaximum) -> Reply:
    """Ask the job's model for one reply to *prompt*, through its provider's SDK, for the
    *maximum* that it takes."""
    if AGENTS[spec.agent].provider == 'anthropic':
        return anthropic_reply(spec.model, prompt, **maximum.anthropic())
    return openai_reply(spec.model, prompt, effort=maximum.openai)
