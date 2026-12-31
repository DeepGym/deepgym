"""Go on in the session of a headless Claude Code that has ended, that of a build or of a second AI.
Both do so by themselves when this machine's Claude Code has renewed the login that they have a copy
of.

The model API then refuses the copy. The session is still in its own home: started there again with
``--resume``, and with the new token, it goes on after the last result it got, under the same id
(seen with Claude Code 2.1.352 and 2.1.358).
"""

from __future__ import annotations

from collections.abc import Callable, Collection
from functools import partial
from subprocess import CompletedProcess

from deepgym.cli_claude_login import claude_credential
from deepgym.factory.build_store import session_events
from deepgym.factory.builder_session import REFUSED, is_refusal

_TOKEN = 'CLAUDE_CODE_OAUTH_TOKEN'
_NOTE = "Claude Code's login was renewed on this machine. It goes on with the new one."
_GO_ON = 'The login was renewed. Go on where you stopped.'


def go_on(
    run: Callable[..., CompletedProcess[str]],
    session: str,
    prompt: str,
    note: str,
    on_line: Callable[[str], None],
) -> CompletedProcess[str]:
    """Run the CLI again in its *session*, with *prompt* as the next message. The *note* says so in
    a line before all that it prints.

    Args:
        run: Runs the CLI with a prompt, and with the options after it, until it ends.
        on_line: Takes the *note*, as it takes what the CLI prints.
    """
    on_line(f'{note}\n')
    result = run(prompt, '--resume', session)
    return CompletedProcess(result.args, result.returncode, f'{note}\n{result.stdout}')


def run_through_renewals(
    start: Callable[[], CompletedProcess[str]],
    run: Callable[..., CompletedProcess[str]],
    env: dict[str, str],
    secrets: set[str],
    on_line: Callable[[str], None],
    say: Callable[[str], None] = partial(print, flush=True),
) -> CompletedProcess[str]:
    """Run the CLI until it ends for another reason than that its login was renewed meanwhile.
    Return one result: the first command line, the last exit code, and all that was printed, where
    a line takes the place of each refusal.

    Args:
        start: Runs the CLI for the first time.
        run: As in :func:`go_on`, for each time after that.
        env: The environment that both give the CLI. It gets each new token.
        secrets: What is hidden, with each token that was used. It gets each new one too.
        on_line: As in :func:`go_on`.
        say: Tells the person of each new login.
    """
    result = start()
    first, printed = result.args, ''
    while (session := _refused(result.stdout)) and (token := _new_token(secrets)):
        secrets.add(token)
        env[_TOKEN] = token
        printed += _without_refusal(result.stdout)
        say(_NOTE)
        result = go_on(run, session, _GO_ON, _NOTE, on_line)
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
