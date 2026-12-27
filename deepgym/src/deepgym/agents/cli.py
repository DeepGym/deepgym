"""Run installed, headless CLIs as unprivileged sandbox processes.

The CLI gets the one provider key it needs, in its environment for that run only, after
explicit consent: the model can read it. The fixed provider public-address tunnel passes
opaque TLS, not verified HTTP routes; a shared CDN can serve other SNI/Host names. Keys
can be used outside CLI accounting. With ``host_relay=True`` the key stays on the host
instead, which forwards the CLI's model calls (see :mod:`deepgym.cli_relay`). These adapters
never grade, replay a parsed tool call, or run the CLI on the host.
"""

from __future__ import annotations

import os
from typing import ClassVar, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, SecretStr

from deepgym.agents.base import AgentResult, Budget, BudgetTracker, Cost, TokenPrices
from deepgym.agents.cli_events import CliEvents
from deepgym.agents.providers import ANTHROPIC_HOST, AnthropicEffort
from deepgym.agents.versions import SUPPORTED_CLIS
from deepgym.cli_codex_log import served_by_codex
from deepgym.cli_codex_login import codex_login
from deepgym.cli_host_login import HostRelay, claude_login
from deepgym.cli_runtime import CliExecutionError, CliRequest, workspace_env
from deepgym.exceptions import DeepGymError, IncompatibleTaskError
from deepgym.models import Observation
from deepgym.session import Session
from deepgym.traces.redacted import redact_trajectory


class _CliAgent(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')
    model: str = Field(min_length=1)
    api_key: SecretStr | None = Field(default=None, exclude=True, repr=False)
    allow_model_credentials: bool = False
    prices: TokenPrices | None = None
    maximum_effort: bool = True
    """Start the CLI at its top reasoning effort, and Codex at its largest context window;
    False leaves the CLI its own defaults."""
    anthropic_effort: AnthropicEffort = 'max'
    anthropic_output_tokens: int | None = Field(default=None, gt=0)
    host_relay: bool = False
    """Keep the model credential on the host: the host's own key or login (``api_key`` if
    given), found as the host's CLI finds it. The CLI calls a relay in the sandbox, and the host
    forwards each call. No model key enters the sandbox, so ``allow_model_credentials`` is not
    needed."""
    provider: ClassVar[Literal['anthropic', 'openai']]

    def run(
        self,
        session: Session,
        initial: Observation,
        *,
        task: str,
        budget: Budget,
    ) -> AgentResult:
        """Run once and record a single Session action containing nested CLI events.

        The final verifier reads the CLI's final reply with only the run's own secrets
        redacted: the key or the relay's credentials, and the workspace id. The result's
        ``final_text`` and ``error`` and the session's record of the reply (a trace's) are
        redacted against all the run printed, a line not kept as an event included.

        Args:
            session: Started sandbox Session with supervised CLI support.
            initial: Observation returned by Session.start.
            task: Task supplied as one literal CLI argument.
            budget: Optional wall deadline, activity cap and USD bound.

        Returns:
            Trajectory and reported usage/cost, including interruption or errors.

        Raises:
            ValueError: If credentials are missing (on the host, with ``host_relay``),
                exposure was not allowed, or a finite USD budget cannot be enforced by this
                CLI or on a login.
            IncompatibleTaskError: If the environment disallows CLI actions or provider
                egress, or web search is off and the command line does not start the CLI.
            DeepGymError: If containment cannot be finalized; the session is ungradable.
        """
        try:
            result = self._run(session, task, budget)
        finally:
            session.finalize_cli()
        return result.model_copy(update={'trajectory': redact_trajectory(session.trajectory)[0]})

    def _run(self, session: Session, task: str, budget: Budget) -> AgentResult:
        tracker = BudgetTracker(budget)
        if self.provider == 'openai' and budget.max_cost_usd is not None:
            raise ValueError(
                'Codex CLI reports usage only after the entire task: a finite USD budget '
                'cannot be enforced; omit max_cost_usd'
            )
        if session.done:
            return tracker.result(session, 'session_done')
        if budget.max_cost_usd == 0:
            return tracker.result(session, 'cost_budget')
        if not self.allow_model_credentials and not self.host_relay:
            raise ValueError(
                'CLI agents expose the provider API key to model-generated commands; '
                'set allow_model_credentials=True to opt in, or host_relay=True to keep '
                'the key on the host'
            )
        if budget.max_cost_usd is not None and self.prices is None:
            raise ValueError(
                'A finite CLI USD budget requires explicit TokenPrices to monitor '
                'each assistant message; the native CLI budget flag is secondary'
            )
        relay, env = self._credentials()
        if relay is not None and relay.billing and budget.max_cost_usd is not None:
            raise ValueError(
                f'{relay.billing}: a finite USD budget cannot be enforced; omit max_cost_usd'
            )
        if tracker.remaining_seconds <= 0:
            return tracker.result(session, 'time_budget')
        events = CliEvents(self.provider, tracker, self.prices, model=self.model)

        def hold(completed: bool) -> None:
            if relay is not None and relay.billing:  # the CLI's list price is not what it pays
                tracker.cost = Cost(provenance=relay.billing)
            events.hold_usage(completed=completed)

        request = CliRequest(
            argv=self._argv(task, budget, relay.args if relay else ()),
            env=env,
            provider=self.provider,
            timeout=tracker.request_timeout,
            codex_maximum_effort=self.provider == 'openai' and self.maximum_effort,
            anthropic_output_tokens=self.anthropic_output_tokens,
            allow_model_credentials=self.allow_model_credentials,
            supported_version=SUPPORTED_CLIS[self.provider].version,
            relay=relay,
        )
        try:
            execution = session.run_cli(request, events.consume)
        except IncompatibleTaskError:  # refused before the CLI started: not the policy's
            raise
        except DeepGymError as exc:
            tracker.cost = tracker.cost.model_copy(
                update={
                    'provenance': tracker.cost.provenance
                    + '; CLI failure: usage may be incomplete',
                }
            )
            reason = tracker.failure(exc)
            hold(completed=False)
            result = tracker.result(session, reason, events.final_text, type(exc).__name__)
            if isinstance(exc, CliExecutionError):
                result = result.model_copy(update={'cli_version': exc.cli_version})
            return result
        except BaseException:
            hold(completed=False)
            tracker.record_unattached(session)
            raise
        if execution.version_error:
            tracker.cost = Cost(usd=0, provenance='CLI version rejected before inference')
            reason = (
                'time_budget'
                if execution.stop_reason == 'time_budget' or tracker.remaining_seconds <= 0
                else 'setup_error'
            )
            result = tracker.result(session, reason, error=execution.version_error)
        else:
            if self.provider == 'openai':  # its own log names the model of each call
                tracker.served_models[:0] = served_by_codex(execution.output, self.model)
            reason = events.finish(
                execution.exit_code, execution.stop_reason, first_action=execution.first_action
            )
            hold(completed=reason == 'completed')
            plain = events.plain_reply(execution.plain_events)  # the final verifier's copy
            result = tracker.result(session, reason, events.final_text, events.error, plain)
        return result.model_copy(update={'cli_version': execution.cli_version})

    def _credentials(self) -> tuple[HostRelay | None, dict[str, str]]:
        """Return the host relay (None without one) and what the CLI's environment gets of the
        host's: the key (none with a relay) and, for Claude Code, the workspace header."""
        given = self.api_key.get_secret_value() if self.api_key else None
        if self.host_relay:
            find = claude_login if self.provider == 'anthropic' else codex_login
            relay = find(api_key=given)
            env: dict[str, str] = {}
            # Only a key sent to the Anthropic API itself takes a workspace, as with
            # anthropic_client(); a login or a gateway does not.
            keyed = 'x-api-key' in relay.headers and (
                urlsplit(relay.upstream).hostname == ANTHROPIC_HOST
            )
        else:
            source = 'ANTHROPIC_API_KEY' if self.provider == 'anthropic' else 'OPENAI_API_KEY'
            # Stripped as the workspace id below is: redaction and the argv rule look for the
            # exact string, so padding around the key would hide the key itself from both.
            key = (os.environ.get(source, '') if given is None else given).strip()
            if not key:
                raise ValueError(f'{source} or api_key is required')
            relay, keyed = None, True
            env = {source if self.provider == 'anthropic' else 'CODEX_API_KEY': key}
        # A key that belongs to a user needs its workspace named, as anthropic_client() names
        # it. The id is no credential: with a relay too, the CLI sends the header itself.
        workspace = os.environ.get('ANTHROPIC_WORKSPACE_ID', '').strip()
        if self.provider == 'anthropic' and workspace and keyed:
            env.update(workspace_env(workspace))
        return relay, env

    def _argv(self, task: str, budget: Budget, relayed: tuple[str, ...] = ()) -> tuple[str, ...]:
        if self.provider == 'anthropic':
            args = (
                SUPPORTED_CLIS[self.provider].command,
                '--print',
                '--verbose',
                '--output-format',
                'stream-json',
                # No user, project or local settings, hooks, CLAUDE.md files, auto-memory
                # or MCP servers are loaded. Unlike --bare, which left only Bash, Read and
                # Edit, safe mode keeps every built-in tool.
                '--safe-mode',
                '--setting-sources',
                '',
                '--strict-mcp-config',
                '--no-session-persistence',
                '--dangerously-skip-permissions',
                '--model',
                self.model,
            )
            if budget.max_cost_usd is not None:
                args += ('--max-budget-usd', str(budget.max_cost_usd))
            if self.maximum_effort:
                args += ('--effort', self.anthropic_effort)
            return (*args, *relayed, '--', task)
        return (
            SUPPORTED_CLIS[self.provider].command,
            'exec',
            '--json',
            '--ephemeral',
            '--ignore-user-config',
            '--skip-git-repo-check',
            '--color',
            'never',
            '--dangerously-bypass-approvals-and-sandbox',
            # At its start Codex would ask OpenAI for switches, which could change a run, and
            # download 100 MB of OpenAI's plugins from GitHub.
            *('--disable', 'statsig_gates', '--disable', 'plugins'),
            '--model',
            self.model,
            # The session sets RUST_LOG for the CLI's own log; the model's commands don't get it.
            '--config',
            'shell_environment_policy.exclude=["RUST_LOG"]',
            *relayed,
            '--',
            task,
        )


class ClaudeCodeAgent(_CliAgent):
    """Drive a sandbox with an installed Claude Code CLI.

    Opt in with ``allow_model_credentials=True``: the agent can read the real API
    key and make additional provider requests. The sandbox namespace and provider
    allowlist remain enforced, but this is not credential isolation or a hard bill
    cap. Claude's native dollar-budget flag complements host event policing.
    ``Budget.max_turns`` counts observed assistant messages; polling can overshoot.
    CLI-reported USD takes precedence over optional caller-rate estimates.
    A finite USD budget requires ``prices`` to stop on per-message reported usage;
    missing usage fails closed. In-flight calls can still exceed the dollar cap.
    With ``ANTHROPIC_WORKSPACE_ID`` set, the CLI names that workspace on each request,
    which a key that belongs to a user, not to one workspace, needs.
    ``host_relay=True`` keeps the key, or the host's Claude Code login, on the host.

    The CLI has its full built-in tool set, less WebSearch unless the environment sets
    ``cli_web_search`` (the session adds that switch). It starts in safe mode with no
    user, project or local settings, so none of the sandbox's hooks, CLAUDE.md files,
    auto-memory or MCP servers are loaded. It runs at ``anthropic_effort``, ``max`` unless
    you set another; ``maximum_effort=False`` leaves the CLI its own default.
    """

    provider: ClassVar[Literal['anthropic']] = 'anthropic'


class CodexAgent(_CliAgent):
    """Drive a sandbox with an installed Codex CLI using explicit API credentials.

    Opt in with ``allow_model_credentials=True`` to expose the real provider key
    to model-generated commands. ``Budget.max_turns`` counts completed activity
    items, including messages, reasoning and tools; it is not a model-call count.
    The host stops at observed boundaries with polling latency. Codex reports token
    usage only after the whole task; finite USD limits therefore fail closed before
    launching. Optional ``prices`` estimate cost from reported usage with provenance.
    Interrupted runs can have unavailable usage/cost. ``host_relay=True`` keeps the key on
    the host and calls the model provider the host's Codex config names.

    The CLI runs at the top reasoning level its own bundled catalog lists for the model,
    and with the largest context window it lists (``max_context_window``), which the
    supervisor reads in the sandbox; the step's metadata records the level as
    ``reasoning_effort``. A model the catalog does not list cannot start that way
    (``setup_error`` on the agent's first action, a judged 0 once it has acted): pass
    ``maximum_effort=False`` to run it at the CLI's own defaults.

    Codex logs the model the provider says answered each call (its ``openai-model``
    header) when that is the model requested, and the agent records it in
    ``served_models``. Another model answering stops the run as a reroute.
    """

    provider: ClassVar[Literal['openai']] = 'openai'
