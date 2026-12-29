"""The copies of what it prints that each E2B command keeps in its sandbox.

E2B drops what a command prints while no client listens to its stream, so a command whose
stream E2B loses would lose that part of its output. Each command keeps whole copies of its
stdout and stderr instead, read back once E2B reports it ended (see
:mod:`~deepgym.sandboxes.e2b.exec_record`).
"""

from __future__ import annotations

import re
import shlex
from collections.abc import Sequence
from typing import TYPE_CHECKING
from uuid import uuid4

from e2b import FileNotFoundException

from deepgym.sandboxes.e2b.contact import NO_START_FILES, QUESTION_S, REQUEST_S

if TYPE_CHECKING:
    from e2b import ProcessInfo
    from e2b import Sandbox as E2BClient

RECORDS = '/var/lib/deepgym-exec'
"""Root's alone, and under /var, which no agent work directory may hold or sit in."""

# One copy of a stream: tee in a shell of its own, which outlives the script's bash, then
# writes tee's exit status and the copy's size to the copy's .done file.
_COPY = (
    '/bin/sh -c \'exec 2>/dev/null; /usr/bin/tee -- "$0"; '
    'echo $? $(/usr/bin/wc -c <"$0") >"$0.done"\''
)
_DONE = re.compile(r'(\d+)(?: (\d+))?')
"""What a .done file holds. The size is missing if it could not be read."""


def new_record() -> str:
    """Return a fresh record's path, without its suffix."""
    return f'{RECORDS}/{uuid4().hex}'


def program_call(command: str, timeout: float | None) -> str:
    """Return the program call that runs *command*, and ends its whole process group after
    *timeout* seconds."""
    timed = f'/usr/bin/timeout --kill-after=2 {timeout} ' if timeout else ''
    return f'{timed}/bin/sh -c {shlex.quote(command)}'


def wrapped(program: str, record: str, spent: Sequence[str]) -> str:
    """Return the bash script that runs *program*, one program call, as exec's command.

    The script first unsets what kept its shell from the image's start files, as bash and other
    programs work differently with it. Then it deletes the *spent* records. It passes on what
    *program* prints and its exit code unchanged. It keeps copies of *program*'s stdout and stderr
    as *record*'s ``.out`` and ``.err``, and each copy gets a ``.done`` file, holding the exit
    status of the ``tee`` that wrote it and the copy's size, once the copy is whole. The copies
    outlive the script, so a script killed while *program* runs still leaves them whole.
    """
    path = shlex.quote(record)
    gone = ' '.join(f'{shlex.quote(name)}.*' for name in spent)
    clear = f'/bin/rm -f -- {gone} 2>/dev/null\n' if spent else ''
    return (
        f'unset {" ".join(NO_START_FILES)}\n'
        f'/bin/mkdir -p -m 700 {shlex.quote(RECORDS)} 2>/dev/null\n'
        f'{clear}'
        'exec 3>&1\n'
        f'{{ {program} | {_COPY} {path}.out; exit "${{PIPESTATUS[0]}}"; }} 2>&1 1>&3 3>&- '
        f'| {_COPY} {path}.err >&2 3>&-\n'
        # In a subshell, as a login shell that calls exit itself reads the image's logout files.
        '(exit "${PIPESTATUS[0]}")'
    )


def runs(process: ProcessInfo, record: str) -> bool:
    """Return True if E2B's *process* runs the script :func:`wrapped` made to keep *record*."""
    return any(record in argument for argument in process.args)


def read_output(client: E2BClient, record: str) -> str | None:
    """Return what the command that kept *record* printed, stdout then stderr, or None if a
    copy is missing or its tee failed, so that it may hold a part only.

    Raises:
        ConnectionAbortedError: If E2B gave something else, such as a web page, or a part.
    """
    # The copies give only what was printed, never whether the command ran or how it ended.
    # Code running as root in the sandbox could rewrite them, but such code can already change
    # what any command in the sandbox prints or reads, so reading them back gives it nothing.
    printed = []
    for copy in (f'{record}.out', f'{record}.err'):
        try:
            said = client.files.read(f'{copy}.done', user='root', request_timeout=QUESTION_S)
            if not said:  # the disk was full
                return None
            if not (done := _DONE.fullmatch(said.strip())):
                raise ConnectionAbortedError(f"E2B gave no record of a command's output: {said}")
            status, size = done.groups()
            if status != '0' or size is None:
                return None
            data = client.files.read(copy, format='bytes', user='root', request_timeout=REQUEST_S)
        except FileNotFoundException:
            return None
        if len(data) != int(size):
            raise ConnectionAbortedError(f"E2B gave {len(data)} bytes of a command's {size}")
        printed.append(bytes(data).decode(errors='replace'))
    return ''.join(printed)
