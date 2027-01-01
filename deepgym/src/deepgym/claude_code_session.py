"""Let the Claude Code of this machine work in a gym's session. A gym whose solver runs commands
then needs no API key to be tried, and no Claude Code in its sandbox.

The model gets DeepGym's tools and no others, the same as from the API agents, and each call is one
step of the session (see :mod:`deepgym.claude_code_server`). So all that it does happens in the
sandbox, and nothing on this machine, where Claude Code and the login stay.

Its replies are taken as the API agents take theirs: each one is on the record as it came, and a
call runs only once its reply is over. Claude Code would let the model go on after one that was cut
off or refused, so it is ended there. After one that broke off it goes on by itself.
"""

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from queue import Empty, SimpleQueue
from typing import BinaryIO

from deepgym.agents.base import (
    AgentResult,
    Budget,
    BudgetExceeded,
    Cost,
    TerminationReason,
    TokenPrices,
)
from deepgym.agents.providers import (
    OUTPUT_BLOCKED,
    AnthropicEffort,
    unresolved_usage,
    validate_budget,
)
from deepgym.agents.tool_episode import SKIPPED, ToolEpisode, reply_text, tool_specs
from deepgym.claude_code_server import ENV, Call, Message, ToolServer
from deepgym.exceptions import DeepGymError, LoginLimitError
from deepgym.json_reading import json_object, whole_json
from deepgym.models import Observation
from deepgym.own_claude_code import Heard, OwnClaudeCode, as_prompt
from deepgym.session import Session
from deepgym.tools import DONE_TOOL
from deepgym.traces.capture import TracedSession

NAME = 'claude-code-outside'
"""What a trace calls this harness, so that nobody takes it for a Claude Code inside the sandbox."""
SYSTEM_PROMPT = (
    'the first message. Claude Code adds a line on what the model is before it, and after the task '
    'its notes on the folder, the system, the model and the date'
)
"""What a trace says of the system prompt of such a run."""
_NOTES = 'The notes on your environment describe another machine, which no tool reaches.'
_FOLDER = (
    'So your working directory is not the one that they name: it is the folder in which each '
    'command starts.'
)
"""Without it a model can begin with ``cd`` to the folder on this machine, which its notes name."""
_ENDS = (
    'When the task is finished, or when it cannot be finished, stop calling tools. What you say '
    'then is your final answer.'
)
_HANGS_S = 3600
"""After so long without a word Claude Code hangs, and the run ends. A model whose stream is silent
it gives up after a quarter of an hour at most (its docs, "Streaming idle watchdogs")."""
_Inbox = SimpleQueue[tuple[str | bytes, BinaryIO | None] | None]
"""The lines of a Claude Code that runs, in the order in which they came. Those to its MCP server
come with the place for the answer. None is the end of what it prints."""


@dataclass(frozen=True)
class ClaudeCodeOutside:
    """The Claude Code of this machine as the agent of a session, at the most output. A limit on
    its time is looked at only when it says something."""

    claude: OwnClaudeCode
    model: str
    prices: TokenPrices | None = None
    effort: AnthropicEffort = 'max'

    def run(
        self, session: Session, initial: Observation, *, task: str, budget: Budget
    ) -> AgentResult:
        """Run the task until Claude Code ends its turn, and return its trajectory without grading.

        Raises:
            ValueError: If required prices are missing or the environment gives a model no tool.
            LoginLimitError: If the login has reached its limit.
        """
        validate_budget(budget, self.prices)
        tools = [tool for tool in tool_specs(session.environment) if tool[0] != DONE_TOOL]
        ends = f'{_NOTES} {_ENDS}' if session.tools else f'{_NOTES} {_FOLDER} {_ENDS}'
        episode, server = ToolEpisode(session, budget, task, initial, ends), ToolServer(tools)
        run = _Run(episode, server, self.prices, self.claude.credential.renew)
        inbox: _Inbox = SimpleQueue()
        asked = (self.model, episode.system, as_prompt(episode.prompt))
        try:
            with (
                server.listening(lambda *line: inbox.put(line)) as args,
                self.claude.started(*asked, *args, effort=self.effort, variables=ENV) as started,
            ):
                printed = (started.process.stdout or (), inbox)
                threading.Thread(target=_read, args=printed, daemon=True).start()
                result = run.until_it_ends(inbox)
            if result is None:
                result = run.broke_down(started.end)
        except LoginLimitError:
            run.put_on_record()
            raise
        except BudgetExceeded as exc:
            result = run.ends(exc.reason)
        except DeepGymError as exc:
            reason = episode.tracker.failure(exc)
            result = run.ends(reason, error=f'Session step failed: {type(exc).__name__}')
        except ValueError as exc:  # Such as arguments nested too deep to keep, as with the API.
            result = run.ends('error', error=f'Invalid reply: {exc}')
        finally:
            episode.record_unattached()
            if isinstance(session, TracedSession):
                session.record_agent_version(run.heard.version)
        return result.model_copy(update={'cli_version': run.heard.version})


def _read(printed: Iterable[str], inbox: _Inbox) -> None:
    with contextlib.suppress(ValueError):  # It was closed, as the run is over.
        for line in printed:
            inbox.put((line, None))
    inbox.put(None)


@dataclass
class _Run:
    """How far a run of Claude Code in a session has come."""

    episode: ToolEpisode
    server: ToolServer
    prices: TokenPrices | None
    renew: str
    """What to do about a login that is refused."""
    heard: Heard = field(default_factory=Heard)
    calls: list[Call] = field(default_factory=list)
    """The calls that wait. Claude Code asks for one before the reply that makes it is over."""
    made: dict[str, list[object]] = field(default_factory=dict)
    """What the model gave each call of the last reply that is over, until the call runs. A server
    that counts the calls of each reply gives an id more than once. What Claude Code passes on has
    other numbers where they are large, as it reads them as JavaScript does."""
    failed: bool = False
    """Whether a call of the last reply failed, so that those after it do not run."""
    told: list[Message] = field(default_factory=list)
    """What the model was told since its last reply: results of its calls, and notes."""
    answer: str = ''
    """What it said in its last reply, after what that goes on from."""
    goes_on: bool = False
    """Whether its next reply goes on from the last one, which broke off."""
    last_word: float = field(default_factory=time.monotonic)
    """When Claude Code last said something, or got the result of a call."""

    def until_it_ends(self, inbox: _Inbox) -> AgentResult | None:
        """Take what Claude Code says until the run is over. None if it ended without a word."""
        while True:
            left = self.last_word + _HANGS_S - time.monotonic()
            try:
                said = inbox.get(timeout=max(0, left))
            except Empty:
                return self.broke_down(f'nothing came from it for {_HANGS_S // 60} minutes')
            if said is None:
                return None
            line, answers = said
            if answers is None:
                if result := self._hears(json_object(line) or {}):
                    return result
            elif call := self.server.takes(line, answers):
                self.calls.append(call)
            if self.calls and self.heard.message and self.heard.said:
                # The reply failed in the middle. That it is over, Claude Code would say after the
                # calls in it.
                if result := self._replied():
                    return result
            while self.calls and not self.heard.message and self._is_made(self.calls[0]):
                call = self.calls.pop(0)
                output, self.failed = self._gives(call)
                if self.episode.session.done:
                    return self.ends('session_done')
                call.answer(output, failed=self.failed)
                self.last_word = time.monotonic()

    def broke_down(self, why: str) -> AgentResult:
        """The result of a run that Claude Code itself ended, in which its model has no part."""
        reason = 'provider_error' if self.episode.answered else 'setup_error'
        return self.ends(reason, error=f'Claude Code: {why}')

    def ends(
        self, reason: TerminationReason, answer: str = '', error: str | None = None
    ) -> AgentResult:
        """The result of the run, which is over."""
        self.put_on_record()
        return self.episode.result(reason, answer, error)

    def put_on_record(self) -> None:
        """Put a reply there that is still open, and what the model was told after it. That waits
        for the next reply or the end, as a call that Claude Code itself refuses is answered before
        the reply that makes it is over."""
        if self.heard.message:
            self._replied()
        for block in self.told:
            result = block.get('type') == 'tool_result'
            self.episode.say('tool' if result else 'user', block.get('text') or block)
        self.told.clear()

    def _is_made(self, call: Call) -> bool:
        """Whether the reply is over that makes *call*. If it doesn't say its block, any reply."""
        return call.block is None or bool(self.made.get(call.block))

    def _gives(self, call: Call) -> tuple[str, bool]:
        """What comes of *call*, and whether it failed."""
        given = call.arguments if call.block is None else self.made[call.block].pop(0)
        return (SKIPPED, True) if self.failed else self.episode.call(call.name, given)

    def _hears(self, line: Message) -> AgentResult | None:
        """Take a *line* that Claude Code prints. The result, if the run ends with it."""
        tracker = self.episode.tracker
        if line.get('type') != 'tool_progress':  # Every half a minute while it waits for a call.
            self.last_word = time.monotonic()
        match line:
            case {'type': 'system', 'subtype': 'init'} if why := self.server.refused(line):
                self.heard.takes(line)  # Which version that is.
                return self.ends('setup_error', error=why)
            case {'type': 'user', 'message': {'content': content}}:
                # A note right after a reply, with no result of a call before it, asks for its rest.
                self.goes_on = not self.told and line.get('isSynthetic') is True
                self.told += content if isinstance(content, list) else [{'text': content}]
            case {'type': 'stream_event', 'event': {'type': 'message_start'}}:
                self.made.clear()  # Claude Code itself refused what has not run by now.
                self.put_on_record()
                tracker.before_turn()
            case {'type': 'system', 'subtype': 'compact_boundary'}:
                summed_up = "Claude Code summed the session up, and doesn't say what that took"
                tracker.add_usage(None, Cost(provenance=summed_up), complete=False)
        if not self.heard.takes(line):
            return None
        return self._is_over(line) if line.get('type') == 'result' else self._replied()

    def _replied(self) -> AgentResult | None:
        """Put the reply on the record that is over, or that broke off: then Claude Code runs the
        calls that are whole in it, and asks its model to go on. The result, if it ends the run."""
        whole = bool(self.heard.message.get('stop_reason'))
        reply = whole_json(self.heard.message if whole else self.heard.broken_off())
        self.heard.message = {}
        for block in reply['content']:
            if block['type'] == 'tool_use':
                self.made.setdefault(block.get('id'), []).append(block['input'])
        self.answer = (self.answer if self.goes_on else '') + reply_text(reply)
        self.failed = self.goes_on = False
        if whole or OUTPUT_BLOCKED in self.heard.said:
            return self.episode.takes(reply, self.prices)
        self.episode.tracker.served_models.append(reply.get('model'))
        self.episode.say('assistant', reply)
        unresolved_usage(self.episode.tracker, reply.get('usage'), 'anthropic')
        return None

    def _is_over(self, line: Message) -> AgentResult:
        """The result of a run that Claude Code ends with *line*.

        Raises:
            LoginLimitError: If that is because the login has reached its limit.
        """
        if why := self.server.refused(line):
            return self.ends('setup_error', error=why)
        answered = self.episode.answered
        if answered and line.get('subtype') == 'success' and not line.get('is_error'):
            return self.ends('completed', self.answer)
        reason, error = self.heard.failure(self.renew, answered=answered)
        return self.ends(reason, error=error)
