"""What stands below the error of an E2B build in which a step failed: which line of the Dockerfile
it was, and the end of what it printed. E2B's own error gives only the exit status.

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
    r'(?:\[builder \d+/\d+\]|Running start command:) (.+?)(?: \[[0-9a-f]{64}\])?', re.S
)
"""A line of the Dockerfile in E2B's log, its hash at the end, or the CMD, which E2B starts last."""
_PRINTED = re.compile(r'\[(?:builder \d+/\d+|unpack|start)\] \[std(?:out|err)\]: (.*)', re.S)
"""What it printed: for a COPY under ``unpack``, for the CMD under ``start``."""


def log_end(logs: Sequence[str], source: str) -> str:
    """The lines to put below a build's error, from its *logs*. Empty if these don't end with a step
    that failed, as when E2B itself fails.

    *source* is the text of all steps, those of DeepGym's own between null characters. Of these the
    command is left out. What looks like a secret in it or in the logs is hidden as in a trace.
    """
    command, printed = '', []
    for entry in logs:
        if said := _PRINTED.fullmatch(entry):
            printed.append(said[1].rpartition('\r')[2])  # a progress bar as it ended
        elif step := _STEP.fullmatch(entry):
            command, printed = step[1], []
    failure = next((entry for entry in logs if entry.startswith('Build failed')), '')
    if not command or not failure:
        return ''
    ours = command in {f'RUN {step} root' for step in source.split('\0')}  # its user is named too
    _, command, said = redactor(())([source, command, '\n'.join(printed)])
    first, *more = command.splitlines()
    which = f', line 1 of {len(more) + 1}' if more else ''
    below = [] if ours else [f'The command{which}: {first.rstrip()}']
    if lines := said.expandtabs().splitlines():
        part = f'last {_LINES} lines' if len(lines) > _LINES else 'end'
        below += [f'The {part} of the build log:', *(f'> {line}' for line in lines[-_LINES:])]
    elif 'failed to run command' in failure:  # of other kinds the log may leave it out
        below += ['It printed nothing.']
    return ''.join(f'\n{line}' for line in below)


def without_secrets(logs: Sequence[str], source: str) -> list[str]:
    """The lines of *logs*, with what looks like a secret in them or in *source* hidden, as in
    :func:`log_end`. What a step printed is read once more without E2B's beginning of the line, in
    which `stdout` would be taken for the name of a value."""
    plain = '\n'.join(said[1] if (said := _PRINTED.fullmatch(entry)) else entry for entry in logs)
    # Each as one text: a key is known by its first and its last line.
    return redactor(())([source, plain, '\n'.join(logs)])[2].split('\n')
