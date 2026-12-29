"""Start a program in a sandbox as another user without privileges, with the image's ``setpriv``.

Only text is made here, for a shell in the sandbox.
"""

from __future__ import annotations

# Sets $no_caps, which takes away each capability of the running kernel by its number. setpriv has
# a word for all of them, -all. But before util-linux 2.37 it refuses that word, and so starts
# nothing, on a kernel with more capabilities than it was built for: in Ubuntu 20.04 and Debian 10
# since Linux 5.8, and in Debian 11 and RHEL 8 as soon as a kernel has one more than today's.
#
# Only where no number can be read is it the word, as in gVisor before September 2023. Anything
# else than a number is refused: setpriv reads the same file, and could take a part of it for one.
#
# cut reads the file, as the setup needs it for its users too and an image may lack cat. The read
# of most shells gets only its first digit.
READ_CAPS = """\
last_cap=$(cut -c1- /proc/sys/kernel/cap_last_cap 2>/dev/null) || true
case $last_cap in
  '') no_caps=-all ;;
  [0-9] | [1-9][0-9])
    no_caps=-cap_0; cap=0
    while [ $cap -lt $last_cap ]; do cap=$((cap + 1)); no_caps=$no_caps,-cap_$cap; done ;;
  *) echo "The kernel does not tell its last capability: $last_cap"; exit 1 ;;
esac
"""


def drop_to(
    setpriv: str, uid: str, gid: str, no_caps: str, *, allow_sudo: bool = False
) -> list[str]:
    """Command prefix that drops to *uid*/*gid* with *no_caps* (see :data:`READ_CAPS`), via
    *setpriv* by path.

    It also sets no-new-privs and empties the bounding set so no setuid binary can
    regain privileges, unless *allow_sudo*: sudo needs both, and its rules then decide.
    """
    lockdown = [] if allow_sudo else [f'--bounding-set={no_caps}', '--no-new-privs']
    return [
        setpriv, f'--reuid={uid}', f'--regid={gid}', '--clear-groups', f'--inh-caps={no_caps}',
        *lockdown, '--',
    ]  # fmt: skip


def must_start(user: str, command: str) -> str:
    """Shell that refuses the sandbox, with what was said, unless *user*'s *command* works."""
    return f'said=$({command} 2>&1) || {{ echo "The {user} cannot work here: $said"; exit 1; }}\n'
