"""The Claude Code of this machine as DeepGym starts it to ask a model, signed in as it is here.

It runs headless in an empty folder, with none of the user's settings, hooks and MCP servers and
none of its own tools, so nothing that a model says reads this machine or acts on it.
:mod:`deepgym.claude_code_reply` asks it for one answer, and :mod:`deepgym.claude_code_session`
lets it work in a gym's session.

With a login, no option takes away what Claude Code adds to a prompt (seen with 2.1.358): a line on
what the model is before it, and notes on the folder, the system, the model and the date after it.
The API adds none of that, so numbers from the two are not to be mixed.
"""

from __future__ import annotations

import contextlib
import subprocess
import tempfile
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from deepgym.agents.base import TerminationReason
from deepgym.agents.cli_failures import CLAUDE_BILLING, failed_call
from deepgym.agents.providers import OUTPUT_BLOCKED, AnthropicEffort
from deepgym.cli_host_login import LOGIN_BILLING
from deepgym.exceptions import LoginLimitError
from deepgym.factory.builder_credentials import HostCredential, authoring_env
from deepgym.factory.builder_temp import claude_temp
from deepgym.json_reading import read_json
from deepgym.process_groups import Held, kill_group_of

# Claude Code's output limit where DeepGym sends no model lookup of its own, as on a host login:
# request the most. It is above every model's upper limit (128000 at most in Claude Code
# 2.1.337's table), and Claude Code clamps it to the model's own ("Capped from X to Y").
MOST_OUTPUT_TOKENS = 1_000_000
_ARGS = (
    *('--print', '--verbose', '--output-format', 'stream-json', '--include-partial-messages'),
    *('--no-session-persistence', '--tools', ''),
    # Nothing that the user set up: no settings, hooks, plugins, skills or MCP servers.
    *('--setting-sources', '', '--strict-mcp-config', '--disable-slash-commands'),
)


def as_prompt(text: str) -> str:
    """*text* as Claude Code takes it for a prompt: one that starts with a slash would run a
    command of its own instead."""
    return f'\n{text}' if text.startswith('/') else text


@dataclass
class Started:
    """A Claude Code that runs, or has."""

    process: subprocess.Popen[str]
    end: str = ''
    """Once it is over: how it ended, for a run in which it said nothing of that itself."""


@dataclass(frozen=True)
class OwnClaudeCode:
    """The Claude Code of this machine: its program, and what it signs in to its model with."""

    binary: str
    credential: HostCredential

    @property
    def unknown_cost(self) -> str | None:
        """Why an answer has no known cost: a login has no price per token, and a key has."""
        return LOGIN_BILLING if 'CLAUDE_CODE_OAUTH_TOKEN' in self.credential.env else None

    @contextlib.contextmanager
    def started(
        self,
        model: str,
        system_prompt: str,
        prompt: str,
        *args: str,
        effort: AnthropicEffort,
        variables: Mapping[str, str] | None = None,
    ) -> Iterator[Started]:
        """Let it ask *model*, at the most output, for as long as the block. It ends with that, as
        it does on Ctrl-C and if this process dies."""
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
            # Only a streamed reply says here how it ended. After a stream without any data it would
            # ask again for one that is none.
            env['CLAUDE_CODE_DISABLE_NONSTREAMING_FALLBACK'] = '1'
            asked, complaints = Path(root, 'prompt'), Path(root, 'stderr')
            asked.write_text(prompt, encoding='utf-8', newline='')
            argv = [self.binary, *_ARGS, '--system-prompt', system_prompt, *args]
            argv += ['--effort', effort, '--model', model]
            with asked.open('rb') as stdin, complaints.open('wb') as stderr, Held(argv) as held:
                process = subprocess.Popen(
                    held.argv,
                    cwd=workspace,
                    env=env | (variables or {}),
                    stdin=stdin,
                    stdout=subprocess.PIPE,
                    stderr=stderr,
                    encoding='utf-8',
                    errors='replace',
                    start_new_session=True,
                    pass_fds=held.pass_fds,
                )
                started = Started(process)
                with process:
                    try:
                        held.release(process.pid)
                        yield started
                    finally:
                        kill_group_of(process)
            said = complaints.read_text(encoding='utf-8', errors='replace').split('\n')
            last = next((line.strip() for line in reversed(said) if line.strip()), 'nothing')
            started.end = f'it ended with code {process.returncode} and no answer. It said: {last}'


@dataclass
class Heard:
    """What Claude Code has printed of its model's reply, or of why there is none."""

    message: dict[str, Any] = field(default_factory=dict)
    """The reply as the API streamed it, as far as it came."""
    version: str | None = None
    said: str = ''
    """Claude Code's own words for a request that failed."""
    kind: str | None = None
    """Its name for what failed."""
    status: int | None = None
    """The HTTP status of that request."""
    at_limit: bool = False
    """Whether the login has reached its limit."""
    lost: bool = False
    """Whether the run ended on a request that failed without an HTTP status: the connection broke,
    say, or its stream fell silent."""

    def takes(self, event: dict[str, Any]) -> bool:
        """Take the next *event*, and tell whether the reply is over. If it broke off, the event
        that starts another try says so, and is not taken."""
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
                failed = event.get('terminal_reason') == 'api_error' or self.kind == 'server_error'
                self.lost = failed and self.status is None
                return True
        return False

    def _streams(self, event: dict[str, Any]) -> bool:
        if not self.message and event.get('type') != 'message_start':
            return False  # The rest of one that was taken before its end.
        match event:
            case {'type': 'message_start', 'message': {**message}}:
                if self.message:
                    return True
                self.message = message | {'content': []}
                self.said, self.kind, self.status = '', None, None
            case {'type': 'content_block_start', 'content_block': {**block}}:
                self.message['content'].append(block)
            case {'type': 'content_block_delta', 'delta': {'partial_json': str(part)}}:
                block = self.message['content'][-1]
                block['input'] = (block['input'] or '') + part  # text until all of it is there
            case {'type': 'content_block_delta', 'delta': {**delta}}:
                block = self.message['content'][-1]
                for part in {'text', 'thinking', 'signature'} & delta.keys():
                    block[part] = block.get(part, '') + delta[part]
            case {'type': 'content_block_stop'}:
                block = self.message['content'][-1]
                if isinstance(given := block.get('input'), str):
                    with contextlib.suppress(ValueError):  # Cut off: it stays the text it is.
                        block['input'] = read_json(given or '{}')  # As the SDK reads no input.
            case {'type': 'message_delta', 'delta': {**delta}}:
                used = {**self.message['usage'], **(event.get('usage') or {})}
                self.message |= delta | {'usage': used}
            case {'type': 'message_stop'}:
                return True
        return False

    def broken_off(self) -> dict[str, Any]:
        """The reply as far as it came, marked as one of the API's is whose stream ended first (see
        :func:`~deepgym.agents.providers.anthropic_message`)."""
        why = 'Response stream ended before completion'
        why = f'Response stream failed: {self.said}' if self.said else why
        details = {'reason': why, 'provider': OUTPUT_BLOCKED not in self.said}
        return self.message | {'status': 'incomplete', 'incomplete_details': details}

    def failure(self, renew: str, *, answered: bool) -> tuple[TerminationReason, str]:
        """How a run ends whose last request failed, and why. *answered* is whether the model has
        said anything before, and *renew* what to do about a login that was refused.

        Raises:
            LoginLimitError: If that is because the login has reached its limit.
        """
        if self.at_limit:
            raise LoginLimitError(
                f'The login of your Claude Code has reached its limit, so no other attempt starts. '
                f'It says: {self.said}'
            )
        no_credit = self.kind == CLAUDE_BILLING
        reason, said = failed_call(
            self.said, self.status, answered=answered, out_of_credit=no_credit
        )
        if OUTPUT_BLOCKED in self.said:
            reason = 'error'
        elif self.lost:
            reason = 'provider_error'
        again = f' {renew}' if renew and self.status == 401 else ''
        return reason, f'Claude Code: {said}{again}'
