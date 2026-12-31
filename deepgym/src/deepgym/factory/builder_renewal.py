"""Go on with a headless build after this machine's Claude Code has renewed the login that the build
has a copy of.

The model API then refuses the copy, and the build's Claude Code ends. Its session is still in the
build's home: started there again with the new token and ``--resume``, it goes on after the last
result it got, under the same id (seen with Claude Code 2.1.352 and 2.1.358).
"""

from __future__ import annotations

from collections.abc import Callable, Collection
from subprocess import CompletedProcess

from deepgym.cli_claude_login import claude_credential
from deepgym.factory.build_store import session_events
from deepgym.factory.builder_session import REFUSED, is_refusal

_TOKEN = 'CLAUDE_CODE_OAUTH_TOKEN'
_NOTE = "Claude Code's login was renewed on this machine. The build goes on with the new one.\n"
_GO_ON = 'The login was renewed. Go on where you stopped.'


def run_through_renewals(
    run: Callable[..., CompletedProcess[str]],
    prompt: str,
    env: dict[str, str],
    secrets: set[str],
    on_line: Callable[[str], None],
) -> CompletedProcess[str]:
    """Run the CLI until it ends for another reason than that its login was renewed meanwhile.
    Return one result: the first command line, the last exit code, and all that was printed, where
    a line takes the place of each refusal.

    Args:
        run: Runs the CLI with a prompt, and with the options after it, until it ends.
        prompt: The first prompt.
        env: The environment that *run* gives the CLI. It gets each new token.
        secrets: What the build hides, with each token it has used. It gets each new one too.
        on_line: Takes that line, as it takes what the CLI prints.
    """
    result = run(prompt)
    first, printed = result.args, ''
    while (session := _refused(result.stdout)) and (token := _new_token(secrets)):
        secrets.add(token)
        env[_TOKEN] = token
        print(_NOTE, end='', flush=True)
        on_line(_NOTE)
        printed += _without_refusal(result.stdout) + _NOTE
        result = run(_GO_ON, '--resume', session)
    return CompletedProcess(first, result.returncode, printed + result.stdout)


def _refused(stdout: str) -> str:
    """The id of the session that printed *stdout*, if the last message there is Claude Code's own
    and says that the model API refused the login, else ''."""
    for event in reversed(session_events(stdout)):
        if event.get('type') in ('assistant', 'user'):
            return str(event.get('session_id', '')) if event.get('error') == REFUSED else ''
    return ''


def _new_token(used: Collection[str]) -> str:
    """The token of the login that this machine's Claude Code has now, '' if it is one of *used* or
    there is none."""
    try:
        token = claude_credential().get(_TOKEN, '')
    except (OSError, ValueError):  # Not readable, or signed out or expired.
        return ''
    return '' if token in used else token


def _without_refusal(stdout: str) -> str:
    lines = stdout.split('\n')
    return '\n'.join(line for line in lines if not any(map(is_refusal, session_events(line))))
