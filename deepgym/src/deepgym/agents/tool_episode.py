"""An episode in which a model acts through tools: the API tools that the environment declares or,
where it declares none, its shell (see :mod:`deepgym.agents.shell`), and done."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from deepgym.agents.base import AgentResult, Budget, TokenPrices
from deepgym.agents.episode import Episode
from deepgym.agents.providers import account, anthropic_ended, anthropic_incomplete
from deepgym.agents.shell import ToolSpec, shell_action, shell_result, shell_tools
from deepgym.exceptions import ActionError
from deepgym.models import Action, MultiTurnEnvironment, Observation
from deepgym.session import Session
from deepgym.tools import DONE_TOOL

_API = (
    "Complete the user task using only the provided tools, which call the application's HTTP "
    'API. Each tool result is a JSON record of the request and the full response. A result '
    'with "uncertain": true means a write may or may not have been applied: check the '
    "application's state before repeating it."
)
_SHELL = (
    'Complete the user task using only the provided tools, which act in a sandbox. Files carry '
    'over from one call to the next, a change of directory or a variable does not.'
)
_CALL_DONE = 'Call done once the task is finished, or when it cannot be finished.'
_LAST_REPLY = 'What you say in that reply is your final answer.'
SKIPPED = 'Not executed: an earlier call in this batch failed'
_DONE_DESCRIPTION = 'End the episode. Call it once the task is finished, or when it cannot be.'
_DONE_SCHEMA = {'type': 'object', 'properties': {}, 'additionalProperties': False}


def tool_specs(env: MultiTurnEnvironment) -> list[ToolSpec]:
    """Each tool the model gets at *env*: the API tools it declares, or else its shell, and done.

    Raises:
        ValueError: If there is none, or no way to say done.
    """
    declared = [(tool.name, tool.description, tool.input_schema) for tool in env.tools]
    tools = declared or shell_tools(env)
    if not tools or 'done' not in env.allowed_actions:
        raise ValueError(
            'no tool for a model: the environment declares no API tools, and does not allow done '
            'together with bash, code or write_file'
        )
    return [*tools, (DONE_TOOL, _DONE_DESCRIPTION, _DONE_SCHEMA)]


def reply_text(reply: dict[str, Any]) -> str:
    """What the model says in a *reply* of Anthropic's, beside its calls."""
    return ' '.join(part['text'] for part in reply['content'] if part['type'] == 'text')


class ToolEpisode(Episode):
    """An episode whose actions are the calls of the environment's tools, and done. *ends* tells
    the model how it ends if that is not by a call of done."""

    def __init__(
        self,
        session: Session,
        budget: Budget,
        task: str,
        initial: Observation,
        ends: str | None = None,
    ) -> None:
        self._shell = None if session.tools else session.environment
        if self._shell:
            self.system = f'{_SHELL} {ends or f"{_CALL_DONE} {_LAST_REPLY}"}'
        else:
            self.system = f'{_API} {ends or _CALL_DONE}'
        self.prompt = f'{task}\n\n{initial.content}' if initial.content else task
        super().__init__(session, budget, self.system, self.prompt)
        self.answer = ''
        """What the model said last in a reply without a call. It is its final answer if the
        reply that calls done says nothing."""

    def takes(self, reply: dict[str, Any], prices: TokenPrices | None) -> AgentResult | None:
        """Put a *reply* of Anthropic's on the record, whole or marked incomplete, and tell how it
        ends the run. None if the run goes on."""
        self.tracker.served_models.append(reply.get('model'))
        self.say('assistant', reply)
        if incomplete := anthropic_incomplete(reply):
            reason, error = incomplete
            return self.result(reason, error=error)
        self.answered = True
        account(self.tracker, reply.get('usage'), prices, 'anthropic')
        if self.tracker.cut_at_output_limit(reply.get('stop_reason')):
            return self.result('output_limit', error='Provider cut off this response')
        if ended := anthropic_ended(reply):
            reason, error = ended
            return self.result(reason, reply_text(reply), error=error)
        return None

    def remind(self, said: str, note: str) -> None:
        """Go on with *note* after a reply without a call, in which the model *said* this."""
        self.answer = self.answers(said)
        self.say('user', note)

    def answers(self, said: str) -> str:
        """The model's answer if it ends with what it *said*: that, unless there is nothing in it
        but blanks."""
        return said if said.strip() else self.answer

    def call(self, name: str, arguments: object) -> tuple[str, bool]:
        """Run one tool call; return its full result and whether it failed.

        A call fails when the session rejects it (unknown tool, arguments its routes don't
        allow) or no response came back. A command that ran has not failed, whatever its exit
        code: the model reads that.
        """
        try:
            if not isinstance(arguments, dict):
                raise ValueError('arguments must be a JSON object')
            if self._shell:
                action = shell_action(self._shell, name, arguments)
            else:
                action = Action(action_type='tool', tool=name, arguments=arguments)
        except ValueError as exc:
            return f'Tool call rejected: {exc}', True
        try:
            observation = self.act(action)
        except ActionError as exc:
            return f'Tool call rejected: {exc}', True
        if self._shell:
            return shell_result(observation), False
        return observation.content, (observation.metadata or {}).get('exit_code') != 0

    def execute(self, calls: Sequence[tuple[str, object]]) -> list[tuple[str, bool]] | None:
        """Run a reply's calls in order; None once its done call ended the episode.

        After a call that failed, the rest are not executed, since they may rest on it:
        each gets an error result instead.
        """
        outcomes: list[tuple[str, bool]] = []
        for name, arguments in calls:
            if outcomes and outcomes[-1][1]:
                outcomes.append((SKIPPED, True))
            elif name == DONE_TOOL:
                self.act(Action(action_type='done'))
                return None
            else:
                outcomes.append(self.call(name, arguments))
        return outcomes
