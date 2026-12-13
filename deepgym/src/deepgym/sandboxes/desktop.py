"""Linux desktop setup shared by the sandbox providers."""

import json
import shlex
from pathlib import PurePosixPath

from deepgym.exceptions import SandboxError
from deepgym.sandboxes.protocol import ExecResult

# PATH of the agent's xfce session, so of every app it starts.
SESSION_PATH = '/usr/local/bin:/usr/bin:/bin'
DISPLAY = ':0'

_CHROMIUM_POLICY = json.dumps(
    {
        'DeveloperToolsAvailability': 2,
        'URLBlocklist': [
            'javascript://*',
            'chrome://*',
            'devtools://*',
            'file://*',
            'view-source:*',
        ],
    }
)

# Terminals, run dialogs, Python's IDLE, and the panel and desktop menus that can launch anything.
# This names known launchers, so it can't be complete: it is defense in depth. What the agent
# can still start runs as the agent, offline. The boundary between the agent and the
# verifier does not depend on this list.
_LAUNCHERS = (
    'xfce4-terminal x-terminal-emulator xterm uxterm xfce4-appfinder exo-open idle idle3 '
    'xfce4-panel xfdesktop xfce4-settings-manager xfce4-settings-editor xfce4-keyboard-settings'
)

# Printed last by the lockdown and startup checks. Without it the desktop counts as not locked down.
LOCKED = 'deepgym-desktop-locked'

# The managed policy goes in every dir a Chromium-family build reads its managed policy from
# (Chromium, Google Chrome, Ubuntu's chromium-browser), so whichever build runs reads it,
# with no binary inspected to guess which build it is.
_POLICY_DIRS = (
    '/etc/chromium/policies/managed',
    '/etc/opt/chrome/policies/managed',
    '/etc/chromium-browser/policies/managed',
)
# Each policy file and every folder above it below /etc: the agent must write none of them,
# since a writable folder would let it swap the file.
_POLICY_FILES = tuple(PurePosixPath(directory, 'deepgym.json') for directory in _POLICY_DIRS)
_POLICY_PATHS = ' '.join(
    str(path)
    for policy in _POLICY_FILES
    for path in (policy, *policy.parents)
    if PurePosixPath('/etc') in path.parents
)

# Where the lockdown links the browser it pinned. launch_app.sh runs exactly this target, so
# the launch is that binary, not whatever its own PATH would find later.
_CHROMIUM_PIN = '/usr/local/bin/deepgym-chromium'

# Finds the browser to pin, run as the agent: the first of these names that setup's own PATH
# finds and the agent can run, the way main ran `chromium` from launch_app.sh as the agent.
# A folder only root can enter (/root/.local/bin ahead of /usr/bin) is skipped, as main's
# lookup skipped it, so the pin is always one the agent can launch. Prints it, or nothing.
_DISCOVER_BROWSER = (
    'PATH={path}; for name in chromium chromium-browser google-chrome; do '
    'if p=$(command -v "$name") && [ -x "$p" ]; then echo "$p"; exit 0; fi; done; exit 1'
)

# Runs as root before the desktop starts, so nothing the session loads predates it. Every
# step must take (nothing is skipped quietly), and the end checks, as the agent, that
# nothing it locked still runs or loads.
_LOCKDOWN = """set -eu
if pgrep -x 'Xvfb|xfce4-session|x11vnc' >/dev/null; then
  echo 'the desktop is already running, ahead of its lockdown'; exit 1
fi
{provider_setup}for dir in {policy_dirs}; do
  mkdir -p "$dir"
  d=$dir
  while [ "$d" != /etc ]; do chown 0:0 "$d"; chmod 755 "$d"; d=$(dirname "$d"); done
  rm -f "$dir/deepgym.json"
  printf %s {policy} > "$dir/deepgym.json"
  chown 0:0 "$dir/deepgym.json"
  chmod 644 "$dir/deepgym.json"
  [ "$(stat -c %u "$dir/deepgym.json")" = 0 ] || {{
    echo "$dir/deepgym.json is not owned by root"; exit 1; }}
done
# The agent looks the browser up (it skips what only root can reach); root pins the result.
launch=$({as_agent} /bin/sh -c {discover_browser}) || launch=
rm -f {chromium_pin}
if [ -n "$launch" ]; then ln -s "$launch" {chromium_pin}; fi
# Thunar's custom actions, "Open Terminal Here" included, all come from its uca plugin, and
# every GLib "Open With" launch, a typed custom command included, runs through
# gio-launch-desktop: find both wherever the image keeps them.
found=$(find /usr \\( -name thunar-uca.so -o -name gio-launch-desktop \\))
case "$found" in *gio-launch-desktop*) ;; *) echo 'gio-launch-desktop not found'; exit 1;; esac
for path in $found; do
  case "$path" in *.so) rm "$path";; *) chmod 000 "$path";; esac
done
rm -f /etc/xdg/Thunar/uca.xml
for bin in {launchers}; do
  if path=$(command -v "$bin"); then chmod 000 "$(readlink -f "$path")"; fi
done
left=$({as_agent} /bin/sh -c {agent_check} check $found)
[ -z "$left" ] || {{ echo "$left"; exit 1; }}
echo {marker}
"""

# Runs as the agent, on the session's PATH: prints each launcher it can still run, each
# plugin or helper path (its arguments) it can still load or run, and each Chromium policy
# file or folder it can still write.
_AGENT_CHECK = """PATH={path}
for bin in {launchers}; do
  if p=$(command -v "$bin") && [ -x "$p" ]; then echo "the agent can still run $bin"; fi
done
for path in "$@"; do
  if [ -r "$path" ] || [ -x "$path" ]; then echo "the agent can still use $path"; fi
done
for path in {unwritable}; do
  if [ -w "$path" ]; then echo "the agent can still write $path"; fi
done
"""


def deadline(timeout: float | None, action_timeout: float) -> float:
    """Seconds one desktop action or screenshot may take: *action_timeout*, or less if
    *timeout* says so."""
    return action_timeout if timeout is None else min(timeout, action_timeout)


def confirm(step: str, done: ExecResult) -> None:
    """Accept a lockdown *step* only if its script exited 0 and printed :data:`LOCKED` last.

    Raises:
        SandboxError: Otherwise.
    """
    if done.exit_code != 0 or done.output.split()[-1:] != [LOCKED]:
        raise SandboxError(f'Refusing the desktop, its {step} failed: {done.output}')


def lockdown(as_agent: str, path: str, provider_setup: str = '') -> str:
    """Build the root script that locks down the desktop before the session starts."""
    agent_check = _AGENT_CHECK.format(
        path=SESSION_PATH, launchers=_LAUNCHERS, unwritable=_POLICY_PATHS
    )
    return _LOCKDOWN.format(
        provider_setup=provider_setup,
        policy=shlex.quote(_CHROMIUM_POLICY),
        policy_dirs=' '.join(_POLICY_DIRS),
        launchers=_LAUNCHERS,
        as_agent=as_agent,
        agent_check=shlex.quote(agent_check),
        discover_browser=shlex.quote(_DISCOVER_BROWSER.format(path=shlex.quote(path))),
        chromium_pin=_CHROMIUM_PIN,
        marker=LOCKED,
    )
