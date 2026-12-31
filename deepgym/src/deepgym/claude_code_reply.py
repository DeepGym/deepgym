"""Ask the Claude Code of this machine for one answer to a prompt. A gym that takes a single answer
then needs no API key.

Each answer is a headless session of its own (see :mod:`deepgym.own_claude_code`), and the prompt is
all that it is asked. Only the first answer counts, as with the API. Claude Code asks the model to
go on after one that was cut off, refused, empty or broken off, so it is ended before that.
"""

from __future__ import annotations

from typing import NamedTuple

from deepgym.agents.completion import Reply, anthropic_answer
from deepgym.agents.providers import AnthropicEffort
from deepgym.json_reading import json_object, whole_json
from deepgym.own_claude_code import Heard, OwnClaudeCode, as_prompt

NAME = 'claude-code'
"""What a trace calls this harness."""
SYSTEM_PROMPT = (
    'none of ours. Claude Code adds a line on what the model is, and after the prompt its notes on '
    'the folder, the system, the model and the date'
)
"""What a trace says of the system prompt of such an answer."""


class Answered(NamedTuple):
    """One answer of the host's Claude Code."""

    reply: Reply
    prompt: str
    """The prompt as Claude Code got it."""
    version: str | None
    """The version of Claude Code, as it says itself."""


def ask(
    claude: OwnClaudeCode, model: str, prompt: str, effort: AnthropicEffort = 'max'
) -> Answered:
    """Let *claude* ask *model* for one answer to *prompt*.

    Raises:
        LoginLimitError: If the login has reached its limit.
    """
    heard, prompt = Heard(), as_prompt(prompt)
    with claude.started(model, '', prompt, '--safe-mode', effort=effort) as started:
        lines = started.process.stdout or ()
        over = any(heard.takes(json_object(line) or {}) for line in lines)
    if not over and not heard.said:
        heard.said = started.end
    return Answered(_reply(heard, claude.credential.renew), prompt, heard.version)


def _reply(heard: Heard, renew: str) -> Reply:
    """The first answer, judged as one from the API is."""
    if heard.message:
        whole = heard.message.get('stop_reason')
        return anthropic_answer(whole_json(heard.message if whole else heard.broken_off()))
    reason, error = heard.failure(renew, answered=False)
    return Reply(response={}, text='', stop_reason=None, termination=reason, error=error)
