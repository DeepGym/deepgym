"""Ask the Claude Code of this machine for one answer to a prompt, signed in as it is here. A gym
that takes a single answer then needs no API key.

Each answer is a headless session of its own, without a tool, in an empty folder, and with none of
the user's settings, hooks and MCP servers. The prompt is all that it is asked. With a login, no
option takes away what Claude Code adds to that (seen with 2.1.358): a line on what the model is
before the prompt, and notes on the folder, the system, the model and the date after it. The API
adds none of that, so numbers from the two are not to be mixed.

Only the first answer counts, as with the API. Claude Code asks the model to go on after one that
was cut off, refused, empty or broken off, so it is ended before that.
"""

from __future__ import annotations

import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

from deepgym.agents.cli_failures import CLAUDE_BILLING, failed_call
from deepgym.agents.completion import Reply, anthropic_answer
from deepgym.agents.providers import OUTPUT_BLOCKED, AnthropicEffort
from deepgym.cli_host_login import LOGIN_BILLING
from deepgym.exceptions import LoginLimitError
from deepgym.factory.builder_credentials import HostCredential, authoring_env
from deepgym.factory.builder_temp import claude_temp
from deepgym.json_reading import json_object, whole_json
from deepgym.process_groups import Held, kill_group_of

# Claude Code's output limit where DeepGym sends no model lookup of its own, as on a host login:
# request the most. It is above every model's upper limit (128000 at most in Claude Code
# 2.1.337's table), and Claude Code clamps it to the model's own ("Capped from X to Y").
MOST_OUTPUT_TOKENS = 1_000_000
SYSTEM_PROMPT = (
    'none of ours. Claude Code adds a line on what the model is, and after the prompt its notes on '
    'the folder, the system, the model and the date'
)
"""What a trace says of the system prompt of such an answer."""
_ARGS = (
    *('--print', '--verbose', '--output-format', 'stream-json', '--include-partial-messages'),
    *('--no-session-persistence', '--system-prompt', '', '--tools', ''),
    # Nothing that the user set up: no settings, hooks, plugins, skills or MCP servers.
    *('--safe-mode', '--setting-sources', '', '--strict-mcp-config'),
)


class Answered(NamedTuple):
    """One answer of the host's Claude Code."""

    reply: Reply
    prompt: str
    """The prompt as Claude Code got it."""
    version: str | None
    """The version of Claude Code, as it says itself."""


@dataclass(frozen=True)
class OwnClaudeCode:
    """The Claude Code of this machine: its program, and what it signs in to its model with."""

    binary: str
    credential: HostCredential

    @property
    def unknown_cost(self) -> str | None:
        """Why an answer has no known cost: a login has no price per token, and a key has."""
        return LOGIN_BILLING if 'CLAUDE_CODE_OAUTH_TOKEN' in self.credential.env else None

    def answer(self, model: str, prompt: str, effort: AnthropicEffort = 'max') -> Answered:
        """Ask *model* for one answer to *prompt*, at the most output.

        Raises:
            LoginLimitError: If the login has reached its limit.
        """
        # A prompt that starts with a slash would run a command of Claude Code's own instead.
        prompt = f'\n{prompt}' if prompt.startswith('/') else prompt
        aside = tempfile.TemporaryDirectory(prefix='deepgym-answer-', ignore_cleanup_errors=True)
        with aside as root, claude_temp() as temp:
            workspace, home = Path(root, 'work').resolve(), Path(root, 'home').resolve()
            workspace.mkdir()
            home.mkdir()
            env = authoring_env('claude', workspace, home, self.credential.env, self.binary)
            env['CLAUDE_CODE_TMPDIR'] = str(temp)
            env['CLAUDE_CODE_MAX_OUTPUT_TOKENS'] = str(MOST_OUTPUT_TOKENS)
            # Else a prompt that names a file as @/path/to/it would send that file along.
            env['CLAUDE_CODE_DISABLE_ATTACHMENTS'] = '1'
            asked = Path(root, 'prompt')
            asked.write_text(prompt, encoding='utf-8', newline='')
            argv = [self.binary, *_ARGS, '--effort', effort, '--model', model]
            heard = _ask(argv, workspace, env, asked)
        return Answered(heard.reply(self.credential.renew), prompt, heard.version)


def _ask(argv: list[str], workspace: Path, env: dict[str, str], prompt: Path) -> _Heard:
    """Run *argv* with *prompt* as its input until the first answer is over. It ends then, as it
    does on Ctrl-C and if this process dies."""
    heard = _Heard()
    complaints = prompt.with_name('stderr')
    with prompt.open('rb') as asked, complaints.open('wb') as stderr, Held(argv) as held:
        process = subprocess.Popen(
            held.argv,
            cwd=workspace,
            env=env,
            stdin=asked,
            stdout=subprocess.PIPE,
            stderr=stderr,
            encoding='utf-8',
            errors='replace',
            start_new_session=True,
            pass_fds=held.pass_fds,
        )
        with process:
            try:
                held.release(process.pid)
                over = any(heard.takes(json_object(line) or {}) for line in process.stdout or ())
            finally:
                kill_group_of(process)
    if not over and not heard.said:
        said = complaints.read_text(encoding='utf-8', errors='replace').split('\n')
        last = next((line.strip() for line in reversed(said) if line.strip()), 'nothing')
        heard.said = f'it ended with code {process.returncode} and no answer. It said: {last}'
    return heard


@dataclass
class _Heard:
    """What Claude Code has printed of the first answer, or of why there is none."""

    message: dict[str, Any] = field(default_factory=dict)
    """The answer as the API streamed it, as far as it came."""
    version: str | None = None
    said: str = ''
    """Claude Code's own words for a request that failed."""
    kind: str | None = None
    """Its name for what failed."""
    status: int | None = None
    """The HTTP status of that request."""
    at_limit: bool = False
    """Whether the login has reached its limit."""

    def takes(self, event: dict[str, Any]) -> bool:
        """Take the next *event*, and tell whether the first answer is over."""
        match event:
            case {'type': 'system', 'subtype': 'init', 'claude_code_version': str(version)}:
                self.version = version
            case {'type': 'stream_event', 'event': {**streamed}}:
                return self._streams(streamed)
            case {'type': 'rate_limit_event', 'rate_limit_info': {**limit}}:
                # A server that is only busy is 'rejected' too, but without either of these.
                a_limit = {'resetsAt', 'errorCode'} & limit.keys()
                self.at_limit = limit.get('status') == 'rejected' and bool(a_limit)
            case {'type': 'assistant', 'error': str(kind), 'message': {'content': [*blocks]}}:
                self.kind, self.status = kind, event.get('api_error_status')
                self.said = '\n'.join(block.get('text', '') for block in blocks)
            case {'type': 'result'}:
                self.said = self.said or str(event.get('result') or event.get('subtype'))
                return True
        return False

    def _streams(self, event: dict[str, Any]) -> bool:
        match event:
            case {'type': 'message_start', 'message': {**message}}:
                if self.message:  # The first one broke off, and this is another try.
                    return True
                self.message = message | {'content': []}
            case {'type': 'content_block_start', 'content_block': {**block}}:
                self.message['content'].append(block)
            case {'type': 'content_block_delta', 'delta': {**delta}}:
                block = self.message['content'][-1]
                for part in {'text', 'thinking', 'signature'} & delta.keys():
                    block[part] = block.get(part, '') + delta[part]
            case {'type': 'message_delta', 'delta': {**delta}}:
                used = {**self.message['usage'], **(event.get('usage') or {})}
                self.message |= delta | {'usage': used}
            case {'type': 'message_stop'}:
                return True
        return False

    def reply(self, renew: str) -> Reply:
        """The first answer as a :class:`Reply`, judged as one from the API is. *renew* says what to
        do about a login that was refused.

        Raises:
            LoginLimitError: If there is none because the login has reached its limit.
        """
        blocked = OUTPUT_BLOCKED in self.said
        if self.message:
            if not self.message.get('stop_reason'):
                why = 'Response stream ended before completion'
                why = f'Response stream failed: {self.said}' if self.said else why
                details = {'reason': why, 'provider': not blocked}
                self.message |= {'status': 'incomplete', 'incomplete_details': details}
            return anthropic_answer(whole_json(self.message))
        if self.at_limit:
            raise LoginLimitError(
                f'The login of your Claude Code has reached its limit, so no other attempt starts. '
                f'It says: {self.said}'
            )
        lost = self.status is None and self.kind == 'server_error'
        no_credit = self.kind == CLAUDE_BILLING
        reason, said = failed_call(self.said, self.status, answered=False, out_of_credit=no_credit)
        reason = 'error' if blocked else 'provider_error' if lost else reason
        again = f' {renew}' if renew and self.status == 401 else ''
        error = f'Claude Code: {said}{again}'
        return Reply(response={}, text='', stop_reason=None, termination=reason, error=error)
