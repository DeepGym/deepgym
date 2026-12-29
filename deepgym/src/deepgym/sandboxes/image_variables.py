"""Which variables of a sandbox are its image's own, and which places they lead to."""

from __future__ import annotations

import posixpath
import re
from collections.abc import Callable, Mapping, Sequence
from typing import NamedTuple

# The others come from the account, the shell, sudo or the provider that starts a command.
_NOT_THE_IMAGES = re.compile(
    r'HOME|LOGNAME|MAIL|OLDPWD|PWD|SHLVL|USER|_|(?:DAYTONA|E2B|MODAL|SUDO)_.*', re.DOTALL
)
_PATH = re.compile(r'/|\.\.?(?:/|\Z)|\Z')
"""How an entry starts that is a path or empty. ``test`` and ``Europe/Berlin`` are settings."""
_URL = re.compile(r'\b[A-Za-z][\w+.-]*://(?=[^/\s])\S*')
_IN_TEXT = re.compile(
    # A path starts anywhere but within a word, or behind an option's letters: "-I/opt/include
    # --require=/opt/start.js", "|/opt/bin/show %s". Two can share a piece: "/opt/a=/opt/b".
    r'(?<![\w./~-])(?:-\w+)?'
    r'(?=(/[^\s"\',;:)]*|\.\.?(?:/[^\s"\',;:)]*|(?=[\s"\',;:)]|\Z))))'
)
# Caches and temporary folders that a tool writes to on every run, each with the letters of REACH
# that rule it out. For each it was tried that such a tool fails if it can't write there and works
# without the variable. No tool makes a temporary folder. What else an image sets is mostly filled
# by it and only read, such as RUSTUP_HOME or GOMODCACHE: only an x rules that out.
# An account that DeepGym made is always offline. If that changes, folders that a tool fills from
# the network have to go as well, such as CARGO_HOME and GOPATH, together with CARGO_NET_OFFLINE and
# GOPROXY.
_WRITTEN = {
    **dict.fromkeys(('TMPDIR', 'TMP', 'TEMP', 'GOTMPDIR'), 'xwm'),
    **dict.fromkeys(('GOCACHE', 'XDG_CACHE_HOME', 'CCACHE_DIR', 'CARGO_TARGET_DIR'), 'xw'),
    **dict.fromkeys(('NPM_CONFIG_CACHE', 'npm_config_cache', 'YARN_CACHE_FOLDER'), 'xw'),
    **dict.fromkeys(('UV_CACHE_DIR', 'GRADLE_USER_HOME'), 'xw'),
}

# Run by an account with paths, this says how each is for it, in one letter before the path: x if it
# can't enter the place, w if it can't write there or make it, m if it isn't there yet, and - if all
# is well. What the shell itself prints, such as a warning, stands before the first \\0.
REACH = r"""printf '\0'
for path; do
  there=$path how=-
  until [ -e "${there:-/}" ]; do there=${there%/*} how=m; done
  [ -w "${there:-/}" ] || how=w
  case $(LC_ALL=C stat -L -- "$path/." 2>&1 >/dev/null) in *': Permission denied') how=x ;; esac
  printf '%s%s\0' "$how" "$path"
done"""


class Part(NamedTuple):
    """What of a variable's value stays or goes by itself."""

    text: str
    listed: bool
    """Whether it is one of several."""
    paths: list[str]
    """Where it leads to."""


def image_variables(env: Mapping[str, str]) -> dict[str, str]:
    """Those of *env* that the image sets."""
    return {name: value for name, value in env.items() if not _NOT_THE_IMAGES.fullmatch(name)}


def for_others(env: Mapping[str, str]) -> dict[str, str]:
    """Those of the image's variables *env* that not only an agent with the image's own user gets:
    all but BASH_ENV. Bash runs that file at each start. The file may be root's, but what it starts
    can lie in the agent's folder, and no look at the variable's own path shows that."""
    return {name: value for name, value in env.items() if name != 'BASH_ENV'}


def in_parts(env: Mapping[str, str], workdir: str) -> dict[str, list[Part]]:
    """Each variable of *env* in its parts: the entries of a list of paths, all of any other value,
    and none of an empty one. A relative path is read in *workdir*."""
    parts = {}
    for name, value in env.items():
        entries = value.split(':') if value else []
        if '://' in value or not (name.endswith(('PATH', 'LIB')) or all(map(is_path, entries))):
            entries = [value]
        parts[name] = [Part(entry, len(entries) > 1, _paths(entry, workdir)) for entry in entries]
    return parts


def paths_of(parts: Mapping[str, Sequence[Part]]) -> list[str]:
    """Everywhere that these variables lead to."""
    return sorted({path for value in parts.values() for part in value for path in part.paths})


def without(
    parts: Mapping[str, Sequence[Part]], goes: Callable[[str, Part], bool]
) -> dict[str, str]:
    """The variables again, less each part that *goes*. One that loses all its parts goes too."""
    env = {}
    for name, value in parts.items():
        stay = [part.text for part in value if not goes(name, part)]
        if stay or not value:
            env[name] = ':'.join(stay)
    return env


def usable(parts: Mapping[str, Sequence[Part]], said: str) -> dict[str, str]:
    """The variables that an account can use, for which :data:`REACH` *said* that."""
    how = {path[1:]: path[0] for path in said.split('\0')[1:-1]}
    return without(
        parts,
        lambda name, part: any(how.get(p, '-') in _WRITTEN.get(name, 'x') for p in part.paths),
    )


def is_path(entry: str) -> bool:
    """Whether *entry* as a whole is a path. An empty one is: programs read it as their folder."""
    return bool(_PATH.match(entry))


def _paths(text: str, workdir: str) -> list[str]:
    """What *text* leads to: all of it, if it is a path, and the paths that stand in it. An address
    with a server's name is none."""
    whole = [text] if is_path(text) else []
    named = [*whole, *_IN_TEXT.findall(_URL.sub(' ', text))]
    return [posixpath.join(workdir, path) for path in named]
