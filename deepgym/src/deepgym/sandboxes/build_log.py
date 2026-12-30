"""What stands below the error of an E2B build in which a step failed, or printed what E2B can't
read: which line of the Dockerfile it was, and what it printed. E2B's own error doesn't say.

Only text is made here. To import it takes no E2B SDK, unlike :mod:`deepgym.sandboxes.e2b`.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from deepgym.redaction import redactor

FAILED = 'E2B build requested'
"""Starts the error of a build that failed. Whatever stands in such an error belongs to it."""

_LINES = 20
"""How many lines of what the step printed are shown, the last ones."""
_STEP = re.compile(
    r'(?:\[(builder \d+/\d+)\]|Running start command:) (.+?)(?: \[[0-9a-f]{64}\])?', re.S
)
"""A line of the Dockerfile in E2B's log, its hash at the end, or the CMD, which E2B starts last."""
_PRINTED = re.compile(r'\[(builder \d+/\d+|unpack|start)\] \[std(?:out|err)\]: (.*)', re.S)
"""What it printed: for a COPY under ``unpack``, for the CMD under ``start``."""
_FAILURE = 'Build failed: '
UNREAD = 'string field contains invalid UTF-8'
"""E2B's error if a step printed a character that it can't read. Its log has U+FFFD for it."""
_AROUND = re.compile('[^\r\n]{0,60}\ufffd[^\r\n]{0,60}')


def log_end(logs: Sequence[str], source: str, error: str) -> str:
    """The lines to put below E2B's *error* of a build, from its *logs*. Empty if these don't end
    with a step that failed, as when E2B itself fails.

    *source* is the text of all steps, those of DeepGym's own between null characters. Of these the
    command is left out. What looks like a secret in it or in the logs is hidden as in a trace.
    """
    below = _unread(logs, source) if UNREAD in error else []
    return ''.join(f'\n{line}' for line in (*below, *_failed_step(logs, source)))


def _steps(logs: Sequence[str]) -> list[tuple[str, list[str]]]:
    """Each command in *logs* with what it printed. The first has no name, for the lines of a step
    that the log doesn't show."""
    steps: list[tuple[str, list[str]]] = [('', [])]
    numbered: dict[str | None, tuple[str, list[str]]] = {}
    for entry in logs:
        if said := _PRINTED.fullmatch(entry):
            where, line = said.groups()
            step = numbered.get(where, steps[0]) if where.startswith('builder') else steps[-1]
            step[1].append(line)
        elif begun := _STEP.fullmatch(entry):
            number, command = begun.groups()
            steps.append((command, []))
            numbered[number] = steps[-1]
    return steps


def _failed_step(logs: Sequence[str], source: str) -> list[str]:
    command, printed = _steps(logs)[-1]
    failure = _failure(logs)
    if not command or not failure:
        return []
    ended = '\n'.join(line.rpartition('\r')[2] for line in printed)  # each progress bar as it ended
    hidden, said = _hidden(logs, source, command, ended)
    below = _named(command, hidden, source)
    if lines := said.expandtabs().splitlines():
        part = f'last {_LINES} lines' if len(lines) > _LINES else 'end'
        below += [f'The {part} of the build log:', *(f'> {line}' for line in lines[-_LINES:])]
    elif 'failed to run command' in failure:  # of other kinds the log may leave it out
        below += ['It printed nothing.']
    return below


def _unread(logs: Sequence[str], source: str) -> list[str]:
    """What to do about a character that E2B can't read, and which step printed it. E2B goes on with
    the steps after that one, so another one can have failed too."""
    below = [
        "E2B fails this build because it can't read a character that a step printed. If that is a "
        'command, let it print nothing: `RUN exec > /dev/null 2>&1 && make`, or '
        '`exec > /dev/null 2>&1` as the first line of a heredoc.'
    ]
    texts = ((command, line) for command, lines in _steps(logs) for line in lines)
    if found := next((text for text in texts if '\ufffd' in text[1]), None):
        hidden, line = _hidden(logs, source, *found)
        below += _named(found[0], hidden, source)
        if around := _AROUND.search(line):  # it isn't in a secret
            below += ['The text around it, with \ufffd for the character:']
            below += [f'> {around[0].expandtabs()}']
    if failure := _failure(logs):
        below += [f'The build log ends with another error: {_hidden(logs, source, failure)[0]}']
    return below


def _failure(logs: Sequence[str]) -> str:
    """Why the build failed, by its log."""
    return next((entry[len(_FAILURE) :] for entry in logs if entry.startswith(_FAILURE)), '')


def _named(command: str, hidden: str, source: str) -> list[str]:
    """The line that names *command*, as *hidden* shows it, unless it is one of DeepGym's own."""
    ours = {f'RUN {step} root' for step in source.split('\0')}  # its user is named too
    if not command or command in ours:
        return []
    first, *more = hidden.splitlines()
    which = f', line 1 of {len(more) + 1}' if more else ''
    return [f'The command{which}: {first.rstrip()}']


def without_secrets(logs: Sequence[str], source: str) -> list[str]:
    """The lines of *logs*, with what looks like a secret in them or in *source* hidden, as in
    :func:`log_end`."""
    # As one text: a key is known by its first and its last line.
    return _hidden(logs, source, '\n'.join(logs))[0].split('\n')


def _hidden(logs: Sequence[str], source: str, *texts: str) -> list[str]:
    """The *texts* without what looks like a secret in them, in *source* or anywhere in *logs*. What
    a step printed is read without E2B's beginning of the line, in which `stdout` would be taken for
    the name of a value."""
    plain = '\n'.join(said[2] if (said := _PRINTED.fullmatch(entry)) else entry for entry in logs)
    return redactor(())([source, plain, *texts])[2:]
