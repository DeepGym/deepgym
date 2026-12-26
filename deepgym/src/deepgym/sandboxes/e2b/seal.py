"""The command that each E2B sandbox boots with, before anything else runs in it."""

from deepgym.sandboxes.e2b.contact import NAME_DAEMON
from deepgym.sandboxes.e2b.exec_output import program_call
from deepgym.sandboxes.protocol import TRUSTED_PATH

# E2B ends every template build by making /usr/local writable by every user, and puts its
# own daemon in /usr/bin the same way. Root runs programs from both, so each sandbox takes
# group and other write access off /usr/local and every folder on root's PATH as it boots,
# before anything else runs in it. A sandbox that can't be sealed is deleted, not used.
# Recursive chmod skips links. The desktop template links /usr/bin/code to a group-writable
# program under /usr/share. Seal linked regular files owned by root too, without following
# links to directories. Session setup still checks every owner and path component.
_SEAL_ROOT_PATH = f"""set -eu
for folder in /usr/local {TRUSTED_PATH.replace(':', ' ')}; do
  [ -e "$folder" ] || continue
  chmod -R go-w "$folder" || exit 1
  set --
  for program in "$folder"/*; do
    if [ -L "$program" ] && [ -f "$program" ] && [ -O "$program" ]; then
      set -- "$@" "$program"
    fi
  done
  if [ "$#" -gt 0 ]; then chmod go-w "$@"; fi
done"""
# Sealing the default template takes under a second; this only ends a boot that hangs.
SEAL_TIMEOUT_S = 600

SEAL = f'{{ {program_call(_SEAL_ROOT_PATH, SEAL_TIMEOUT_S)} && {NAME_DAEMON}; }}'
"""Seals root's programs, then names E2B's daemon, whose child is the shell around both."""
