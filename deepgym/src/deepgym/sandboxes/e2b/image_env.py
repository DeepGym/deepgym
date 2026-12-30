"""What an image sets, with ENV and in the start files of a login shell, such as /etc/profile. A
sandbox reads both once, as it starts, for all its commands.

E2B gives what ENV sets to the build of a template, not to its sandboxes, so the last step of a
build keeps it in a file.
"""

from __future__ import annotations

import base64
import re
import shlex
from collections.abc import Iterable, Sequence
from itertools import takewhile

from deepgym.sandboxes.image_variables import image_variables
from deepgym.sandboxes.protocol import TRUSTED_PATH

RECORD = '/etc/deepgym-image-env'
"""NAME=VALUE entries that each end in a NUL, as in /proc/PID/environ. A template that DeepGym
did not build can bring this file too, so its name and format stay as they are."""

READ = (
    # By way of a file, as a start file can print something, or start a program that stays.
    '{ said=$(mktemp); '
    """/bin/bash -l -c '/usr/bin/env -0 >|"$0"' "$said" >/dev/null 2>&1; """
    'echo "login-env $(base64 <"$said" | tr -d "\\n")"; rm -f "$said"; '
    f'if [ -f {RECORD} ]; then echo "image-env $(base64 <{RECORD} | tr -d "\\n")"; fi; }}'
)
"""Prints the variables of a login shell, and the record, if there is one, for :func:`recorded`."""
_PRINTED = re.compile(r'^(login|image)-env (\S*)$', re.MULTILINE)

NO_RECORD = (
    'This E2B template has no record of what its image sets with ENV, so the tests get none of it: '
    'https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/sandboxes.md#per-environment-images'
)

_PROFILE = '/etc/profile.d/zz-deepgym-path.sh'
KEEP_PATH = (
    "mkdir -p /etc/profile.d && printf '%s\\n' "
    '\'path=$(tr "\\0" "\\n" < /proc/$$/environ | sed -n "s/^PATH=//p")\' '
    '\'[ -z "$path" ] || export PATH="$path"\' \'unset path\' '
    f'> {_PROFILE} && chmod 644 {_PROFILE}'
)
"""A build step, as root. E2B starts each later one in a login shell, whose profile sets PATH anew.
This has the shell keep the PATH that it was started with, until :func:`record`."""

_MARK = '# deepgym'
_NO_START_FILE_FOR_A_VALUE = (
    """case ${BASH_EXECUTION_STRING-} in 'printf "'*'"' | 'cd "'*'" && pwd') """
    f'exec /bin/bash -c "$BASH_EXECUTION_STRING" ;; esac {_MARK}'
)
NO_GREETING = (
    f"profile=$(cat /etc/profile); printf '%s\\n' {shlex.quote(_NO_START_FILE_FOR_A_VALUE)} "
    '"$profile" > /etc/profile'
)
"""A build step, as root, for an image that can print a greeting at login. E2B reads the value of an
ENV, USER or WORKDIR line from what a login shell prints, so a greeting gets into it or ends the
build. After this step the shell for such a value reads no start file, until :func:`record`."""
_GREETING_AGAIN = (
    f"profile=$(sed '/{_MARK}$/d' /etc/profile); printf '%s\\n' \"$profile\" > /etc/profile\n"
)


def record(
    known: Sequence[str] = (), build_args: Iterable[str] = (), *, no_greeting: bool = False
) -> str:
    """The build step, as root, that keeps what the image sets, without *build_args*. It is for
    bash, which E2B starts each step in. With *no_greeting* it undoes :data:`NO_GREETING`.

    What is *known* of that, NAME=VALUE each, is kept as it stands, and any other variable as the
    step has it: if the image prints a greeting at login, E2B puts that in front of ENV's values.
    """
    names = [entry.partition('=')[0] for entry in known]
    others = '|'.join(["''", *map(shlex.quote, [*names, *build_args])])
    return (
        f'rm -f {_PROFILE}\n'
        f'{_GREETING_AGAIN if no_greeting else ""}'
        '{\n'
        "while IFS= read -rd '' entry; do\n"
        f'case ${{entry%%=*}} in {others}) ;; *) printf \'%s\\0\' "$entry" ;; esac\n'
        'done < /proc/$$/environ\n'
        + ''.join(f"printf '%s\\0' {shlex.quote(entry)}\n" for entry in known)
        + f'}} > {RECORD}'
    )


def recorded(printed: str) -> tuple[dict[str, str], dict[str, str] | None]:
    """What the image sets, from what :data:`READ` *printed*, and what ENV alone sets, or None if
    there is no record. If both ENV and a start file set a variable, ENV's value counts, but PATH
    has the folders of both."""
    said = {kind: _variables(entries) for kind, entries in _PRINTED.findall(printed)}
    at_login, image = said.get('login', {}), said.get('image', {})
    env = {**at_login, **image}
    if 'PATH' in at_login and 'PATH' in image:
        env['PATH'] = _both(at_login['PATH'], image['PATH'])
    return env, said.get('image')


def _variables(entries: str) -> dict[str, str]:
    said = base64.b64decode(entries).decode(errors='replace').split('\0')
    return image_variables(dict(entry.split('=', 1) for entry in said if '=' in entry))


def _both(at_login: str, image: str) -> str:
    """The folders of a login shell's PATH and of ENV's, *image*, each once. A login shell begins
    anew with the usual ones: what the start files put in front of them stays in front of all, and
    what they put behind comes last."""
    usual, folders = TRUSTED_PATH.split(':'), at_login.split(':')
    front = takewhile(lambda folder: folder not in usual, folders)
    return ':'.join(dict.fromkeys([*front, *image.split(':'), *folders]))
