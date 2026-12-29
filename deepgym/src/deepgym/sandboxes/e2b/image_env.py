"""What an image sets with ENV. E2B gives it to the build of a template, not to its sandboxes, so
the last step of a build keeps it in a file, which a sandbox reads once, as it starts."""

from __future__ import annotations

import base64
import re
import shlex
from collections.abc import Iterable

RECORD = '/etc/deepgym-image-env'
"""NAME=VALUE entries that each end in a NUL, as in /proc/PID/environ. A template that DeepGym
did not build can bring this file too, so its name and format stay as they are."""

READ = f'if [ -f {RECORD} ]; then echo "image-env $(base64 <{RECORD} | tr -d "\\n")"; fi'
"""Prints the record, if there is one, for :func:`recorded`."""
_PRINTED = re.compile(r'^image-env (\S*)$', re.MULTILINE)
# What E2B and the shell set in a build themselves.
_NOT_THE_IMAGES = re.compile(r'HOME|LOGNAME|OLDPWD|PWD|SHLVL|USER|_|E2B_.*')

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


def record(build_args: Iterable[str] = ()) -> str:
    """The build step, as root, that keeps what the image sets, without *build_args*. It is for
    bash, which E2B starts each step in."""
    names = '|'.join(["''", *map(shlex.quote, build_args)])
    return (
        f'rm -f {_PROFILE}\n'
        "while IFS= read -rd '' entry; do\n"
        f'case ${{entry%%=*}} in {names}) ;; *) printf \'%s\\0\' "$entry" ;; esac\n'
        f'done < /proc/$$/environ > {RECORD}'
    )


def recorded(printed: str) -> dict[str, str] | None:
    """What the image sets, from what :data:`READ` *printed*, or None if there is no record."""
    if not (found := _PRINTED.search(printed)):
        return None
    entries = base64.b64decode(found[1]).decode(errors='replace').split('\0')
    said = dict(entry.split('=', 1) for entry in entries if '=' in entry)
    return {name: value for name, value in said.items() if not _NOT_THE_IMAGES.fullmatch(name)}
