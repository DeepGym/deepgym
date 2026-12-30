"""Shell steps an E2B build runs as root so DeepGym sessions can start on a task's image.

A step that finds an image DeepGym can't use prints a line holding :data:`REFUSAL` and its
reason, and fails, so the build stops before any sandbox starts and :func:`refusal` reads
why from the build's log. Only text is made here, so importing it needs no E2B SDK, which
:mod:`deepgym.sandboxes.e2b` imports.
"""

from __future__ import annotations

import itertools
import re
import shlex
from collections.abc import Iterable, Mapping
from pathlib import Path

from deepgym.image_python import HARBOR_PYTHON, source_of
from deepgym.sandboxes import sealed_path
from deepgym.sandboxes.protocol import TRUSTED_PATH

REFUSAL = 'DeepGym cannot use this image: '
"""Starts the reason a step gives for refusing the image."""
_NO_REASON = "its python3 can't run DeepGym's files, which need Python {}.{} or newer".format(
    *HARBOR_PYTHON
)
"""The reason if a step gives none: a file of ours ended before it could say one."""

# How each package manager DeepGym knows installs packages, in the order they are looked for.
# A failed install fails the build: `set -e` stops at the update, which `&&` would hide.
_INSTALLERS = {
    'apt-get': 'apt-get update; DEBIAN_FRONTEND=noninteractive '
    'apt-get install -y --no-install-recommends',
    'apk': 'apk add --no-cache',
    'dnf': 'dnf install -y',
    'yum': 'yum install -y',
}

# What a session runs as root beyond POSIX sh. Each check prints what it finds missing.
_SESSION_CHECKS = (
    *(
        f'command -v {tool} >/dev/null || printf " {tool}"'
        for tool in (
            'bash',
            'python3',
            'setpriv',
            'nsenter',
            'unshare',
            'mount',
            'setsid',
            'useradd',
            'nologin',
        )
    ),
    # GNU coreutils options, which busybox's env, realpath and timeout lack.
    '/usr/bin/env --chdir=/ true 2>/dev/null || printf " env --chdir"',
    'realpath -ez / >/dev/null 2>&1 || printf " realpath -ez"',
    '/usr/bin/timeout --kill-after=1 60 true 2>/dev/null || printf " timeout --kill-after"',
)

# The shell a session gives the accounts it adds (see deepgym.session). Where an image has
# nologin only elsewhere, as Alpine does, useradd warns on stderr, which a session reads with
# the setup's output.
_NOLOGIN = '/usr/sbin/nologin'

# The packages that give what _SESSION_CHECKS looks for. Fedora and RHEL images already have
# GNU coreutils, some as coreutils-single, which the coreutils package conflicts with.
_SESSION_PACKAGES = {
    'apt-get': 'bash coreutils mount passwd python3 util-linux',
    'apk': 'bash coreutils python3 shadow util-linux',
    'dnf': 'bash python3 shadow-utils util-linux',
    'yum': 'bash python3 shadow-utils util-linux',
}


def _refuse(reason: str) -> str:
    """Shell that prints :data:`REFUSAL` and *reason* (text for double quotes), then fails.

    The marker is printed in two parts, so a build log that shows the command itself never
    holds it whole: only the printed reason does.
    """
    head, tail = REFUSAL[:7], REFUSAL[7:]
    return f'printf "%s%s%s\\n" {shlex.quote(head)} {shlex.quote(tail)} "{reason}"; exit 1'


def _install(packages: Mapping[str, str], lacking: str) -> str:
    """Shell that installs *packages*, named per package manager, with the first one the
    image has, or refuses an image that has none; *lacking* says what it lacks."""
    branches = [
        f'{"elif" if index else "if"} command -v {manager} >/dev/null; then '
        f'{_INSTALLERS[manager]} {names}'
        for index, (manager, names) in enumerate(packages.items())
    ]
    *others, last = _INSTALLERS
    none = f'{lacking}, with no {", ".join(others)} or {last} to install it'
    return '\n'.join([*branches, f'else {_refuse(none)}', 'fi'])


SESSION_TOOLS = '\n'.join(
    (
        'set -eu',
        f'export PATH={TRUSTED_PATH}',  # where a session's root commands look
        f'lacking() {{ {"; ".join(_SESSION_CHECKS)}; }}',
        'missing=$(lacking)',
        'if [ -n "$missing" ]; then',
        _install(_SESSION_PACKAGES, 'it lacks$missing'),
        'missing=$(lacking)',
        f'[ -z "$missing" ] || {{ {_refuse("it still lacks$missing")}; }}',
        'fi',
        f'[ -e {_NOLOGIN} ] || ln -s "$(command -v nologin)" {_NOLOGIN}',
    )
)
"""Adds what a session runs as root (python3, bash, util-linux, useradd, nologin, GNU
coreutils) when the image lacks any of it, with apt-get, apk, dnf or yum, and puts nologin
where a session looks for it."""

SEAL = '\n'.join(
    (
        'set -eu',
        f'export PATH={TRUSTED_PATH}',
        'if ! why=$(python3 -I -c '
        f'{shlex.quote(Path(sealed_path.__file__).read_text(encoding="utf-8"))} '
        f'--fix {shlex.join(TRUSTED_PATH.split(":"))}); then',
        _refuse('$why'),
        'fi',
    )
)
"""Gives root what root runs through the system PATH where that is safe, and refuses the
image where it isn't (see :mod:`deepgym.sandboxes.sealed_path`). Needs python3, so it runs
after :data:`SESSION_TOOLS`."""

NODE = '\n'.join(
    (
        'set -eu',
        'if ! command -v npm >/dev/null; then',
        _install(dict.fromkeys(_INSTALLERS, 'nodejs npm git ca-certificates'), 'it lacks npm'),
        'fi',
    )
)
"""Adds Node, npm and git for the CLIs when the image has no npm."""


def install_clis() -> str:
    """Installs the tested CLIs with npm, or without it where the image's Node is too old for that
    (see :mod:`deepgym.sandboxes.cli_unpack`): older than 16, on glibc. Of these only Node 14 can
    do it, with an npm 6 that runs install scripts as root."""
    # Imported here: the agents load the sandboxes.
    from deepgym.agents.versions import SUPPORTED_CLIS, cli_install_command

    clis = [(cli.command, cli.package, cli.version) for cli in SUPPORTED_CLIS.values()]
    unpack = shlex.join(['python3', '-I', '-c', source_of('sandboxes/cli_unpack.py')])
    return '\n'.join(
        (
            NODE,
            'case "$(getconf GNU_LIBC_VERSION 2>/dev/null) $(node --version) $(npm --version) '
            '$(npm config get unsafe-perm -g)" in',
            "*' v14.'*' 6.'*' true') too_old= ;;",
            "glibc*' v'[0-9].*|glibc*' v1'[0-5].*) too_old=yes ;;",
            '*) too_old= ;;',
            'esac',
            'if [ -n "$too_old" ]; then',
            'registry=$(npm config get registry -g)',
            f'export PATH={TRUSTED_PATH}',
            f'{unpack} "$registry" {shlex.join(itertools.chain(*clis))}',
            'else',
            cli_install_command(),
            'claude --version && codex --version',
            'fi',
        )
    )


_NO_TIMEOUT = re.compile(r'/usr/bin/timeout\b.*(unrecognized option|no such file)', re.DOTALL)


def setup_failure(output: str) -> str:
    """Why the setup of an image's sandbox failed with *output*, in plain words if the image lacks
    GNU ``timeout``, which runs every command there."""
    if _NO_TIMEOUT.search(output):
        return (
            'the image has no GNU timeout, only the one of BusyBox or none, and every command here '
            'runs under it. Install coreutils in the image'
        )
    return output


def refusal(logs: Iterable[str]) -> str | None:
    """The reason a step gave for refusing the image, from the build's log lines; None if
    no step refused it."""
    for entry in logs:
        for line in entry.splitlines():
            _, refused, reason = line.partition(REFUSAL.rstrip())
            if refused:
                return REFUSAL + (reason.strip() or _NO_REASON)
    return None
