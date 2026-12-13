"""Daytona's desktop (xfce + Chromium), run as a live session's agent user."""

from __future__ import annotations

import shlex
from collections.abc import Callable

from deepgym.exceptions import ActionError, SandboxError
from deepgym.models import Action
from deepgym.sandboxes.daytona.sandbox import DaytonaSandbox
from deepgym.sandboxes.desktop import DISPLAY, LOCKED, SESSION_PATH, confirm, deadline, lockdown
from deepgym.sandboxes.protocol import ExecResult

# Daytona starts the xfce session by name, and no folder ahead of /usr/local/bin on its
# PATH has one (the check after start proves the session is the agent's). The wrapper
# reruns itself as root, then starts the session as the agent in its offline network
# namespace, on a D-Bus of its own.
_SESSION_WRAPPER = """#!/bin/sh
[ "$(id -u)" = 0 ] || exec sudo -n -E "$0" "$@"
exec {as_agent} env -i DISPLAY="$DISPLAY" HOME={home} LANG="$LANG" LC_ALL="$LC_ALL" \\
  PATH={path} dbus-run-session -- /usr/bin/xfce4-session "$@"
"""

# x11vnc runs as the sudoer outside the agent's network namespace and by default acts on
# root-window properties any X client can set: VNC_CONNECT (connect out) and X11VNC_REMOTE
# (remote control). Turn both off, and with -safer its -gui and -connect file channels too.
_X11VNC_RC = 'novncconnect\nnoremote\nnocmds\nsafer\n'
# The only flags x11vnc may run with: the ones Daytona starts it with. Any other flag, such
# as one that skips that file or undoes a line of it, refuses the desktop.
_X11VNC_FLAGS = '-display -forever -shared -rfbport'

# Proves remote control is off by asking the running x11vnc, not by reading its argv. The
# probe ignores any rc file (-norc), so an rc "connect" line can't send the query elsewhere.
# Only the answer measured on a locked desktop means "off": the query went out over this
# display's X11VNC_REMOTE property and no x11vnc server at this display took it (exit 1). An
# answer means it's on; anything else means the probe proved nothing, so the desktop is refused.
_X11VNC_REMOTE_OFF = """probe_rc=0
probe=$(timeout 8 x11vnc -norc -display {display} -Q ping 2>&1) || probe_rc=$?
case "$probe" in *ans=*)
  echo 'x11vnc still answers remote control, so -noremote did not take effect'; exit 1;;
esac
sent='"qry=ping" via X11VNC_REMOTE X property'
none='could not connect to an x11vnc server at {display} '
case "$probe_rc:$probe" in
  "1:"*"$sent"*"$none"*) ;;
  *) echo "the x11vnc remote-control probe proved nothing (exit $probe_rc): $probe"; exit 1;;
esac"""

_PREPARE = """rm -f /usr/local/bin/xfce4-session
printf %s {wrapper} > /usr/local/bin/xfce4-session
chmod 755 /usr/local/bin/xfce4-session
# x11vnc reads ~/.x11vncrc, with the HOME Daytona's daemon (pid 1) runs with. It runs as
# that home's owner, not root, so the file must be owned by and readable to that user, or
# x11vnc silently skips it and none of the options below take effect.
home=$(tr '\\0' '\\n' < /proc/1/environ | sed -n 's/^HOME=//p')
[ -d "$home" ] || {{ echo "x11vnc has no home to read its options from: '$home'"; exit 1; }}
printf %s {rc} > "$home/.x11vncrc"
chown "$(stat -c %u:%g "$home")" "$home/.x11vncrc"
chmod 600 "$home/.x11vncrc"
"""

# Runs as root once Daytona has started the desktop: the session must be the agent's (so the
# wrapper ran), the rc file must be the one x11vnc's own user can read, and remote control
# must actually be off. The last check queries the running x11vnc instead of trusting its
# argv, which x11vnc rewrites to hide flags like -passwd and -norc; the argv allowlist stays
# as defense in depth for a flag it does show.
_CHECK_STARTED = """set -eu
agent=$(stat -c %u {home})
owners= vnc=
for _ in $(seq 60); do
  owners=$(ps -C xfce4-session -o uid= | tr -d ' ' | sort -u)
  if [ "$owners" = "$agent" ] && vnc=$(pgrep -x x11vnc); then break; fi
  sleep 0.5
done
[ "$owners" = "$agent" ] || {{
  echo "xfce4-session runs as uid '$owners', not as the agent ($agent)"; exit 1; }}
[ -n "$vnc" ] || {{ echo 'x11vnc is not running'; exit 1; }}
for pid in $vnc; do
  args=$(tr '\\0' '\\n' < /proc/$pid/cmdline)
  for arg in $(printf '%s\\n' "$args" | tail -n +2 | sed 's/^--/-/'); do
    case "$arg" in -*) case " {flags} " in *" $arg "*) ;; *)
      echo "x11vnc runs with $arg, which is not an allowed flag"; exit 1;; esac;; esac
  done
  home=$(tr '\\0' '\\n' < /proc/$pid/environ | sed -n 's/^HOME=//p')
  rc="$home/.x11vncrc"
  rc_owner=$(stat -c %u "$rc")
  vnc_user=$(stat -c %u /proc/$pid)
  [ "$rc_owner" = "$vnc_user" ] || {{
    echo "x11vnc cannot read $rc as the user it runs as"; exit 1; }}
  [ "$(cat "$rc")" = "$(printf %s {rc_value})" ] || {{
    echo "x11vnc reads no lockdown options from $home"; exit 1; }}
done
{remote_off}
echo {marker}
"""


class DaytonaDesktop:
    """Daytona's xfce desktop, run as a session's agent user instead of the sudoer.

    Daytona starts Xvfb, the xfce session and x11vnc as the sandbox's default user, a
    passwordless sudoer whose processes also relay every command's output, and whatever
    a GUI app can start, the agent driving it can too. So the session (window manager,
    file manager, panels, and every app they start) runs as the agent, offline, and the
    lockdown removes the usual ways out of the GUI. Only Xvfb, x11vnc and Daytona's input
    relay stay with the sudoer; none of them runs commands for X clients. The lockdown
    fails closed: a step that doesn't take, or an image laid out other than it expects,
    stops the session instead of starting a desktop that isn't locked down.
    """

    def __init__(self, box: DaytonaSandbox, action_timeout: int, start_timeout: int) -> None:
        self._box = box
        self._action_timeout = action_timeout
        self._start_timeout = start_timeout

    def start(
        self, as_agent: str, home: str, path: str, as_root: Callable[[str, int], ExecResult]
    ) -> None:
        """Lock the desktop down, start it with its session run through *as_agent*, then
        check that the running desktop took the lockdown.

        Args:
            as_agent: Root command prefix that runs a command as the agent, offline.
            home: The agent's home directory.
            path: The PATH setup runs with; the browser it finds is pinned for launch_app.sh.
            as_root: Runs a script as root, out of the image's environment, with a timeout.

        Raises:
            SandboxError: If a lockdown step or check fails, or the desktop doesn't start.
        """
        wrapper = _SESSION_WRAPPER.format(as_agent=as_agent, home=home, path=SESSION_PATH)
        rc = shlex.quote(_X11VNC_RC)
        prepare = _PREPARE.format(wrapper=shlex.quote(wrapper), rc=rc)
        confirm('lockdown', as_root(lockdown(as_agent, path, prepare), 60))
        self.start_computer_use()
        check = _CHECK_STARTED.format(
            home=shlex.quote(home), flags=_X11VNC_FLAGS, rc_value=rc,
            remote_off=_X11VNC_REMOTE_OFF.format(display=DISPLAY), marker=LOCKED,
        )  # fmt: skip
        confirm('check', as_root(check, 60))

    def start_computer_use(self) -> None:
        """Start Daytona's computer use: the screen, its input relay and VNC.

        Raises:
            SandboxError: If it doesn't start.
        """
        try:
            self._box.computer_use.start(request_timeout=self._start_timeout)
        except Exception as exc:
            raise SandboxError(f'Failed to start desktop: {exc}') from exc

    def act(self, action: Action, *, timeout: float | None = None) -> None:
        """Apply a GUI action through Daytona computer use.

        Raises:
            ActionError: If the desktop rejects the input (e.g. an unknown key name).
            SandboxError: If the Daytona computer-use call fails for any other reason.
        """
        try:
            self._dispatch(action, timeout=timeout)
        except ActionError:
            raise
        except Exception as exc:
            # ponytail: Daytona reports bad input as a generic daemon 500, so match its wording.
            message = str(exc).lower()
            if 'invalid' in message or 'unsupported' in message:
                raise ActionError(f'{action.action_type} rejected: {exc}') from exc
            raise SandboxError(f'{action.action_type} failed: {exc}') from exc

    def _deadline(self, timeout: float | None) -> float:
        """Seconds one computer-use call may take (see :func:`deadline`)."""
        return deadline(timeout, self._action_timeout)

    def _dispatch(self, action: Action, *, timeout: float | None = None) -> None:
        mouse = self._box.computer_use.mouse
        keyboard = self._box.computer_use.keyboard
        deadline = self._deadline(timeout)
        match action.action_type:
            case 'click':
                mouse.click(action.x, action.y, request_timeout=deadline)
            case 'double_click':
                mouse.click(action.x, action.y, double=True, request_timeout=deadline)
            case 'right_click':
                mouse.click(action.x, action.y, button='right', request_timeout=deadline)
            case 'move':
                mouse.move(action.x, action.y, request_timeout=deadline)
            case 'drag':
                mouse.drag(action.x, action.y, action.to_x, action.to_y, request_timeout=deadline)
            case 'scroll':
                mouse.scroll(
                    action.x, action.y, action.content, action.amount, request_timeout=deadline
                )
            case 'type':
                keyboard.type(action.content, request_timeout=deadline)
            case 'key':
                keyboard.hotkey(action.content, request_timeout=deadline)

    def screenshot(self, *, timeout: float | None = None) -> str:
        """Return a full-resolution PNG so pixel coordinates match click targets.

        Raises:
            SandboxError: If the screenshot fails.
        """
        from daytona import ScreenshotOptions

        try:
            shot = self._box.computer_use.screenshot.take_compressed(
                ScreenshotOptions(fmt='png', scale=1.0), request_timeout=self._deadline(timeout)
            )
        except Exception as exc:
            raise SandboxError(f'Failed to take screenshot: {exc}') from exc
        return shot.screenshot
