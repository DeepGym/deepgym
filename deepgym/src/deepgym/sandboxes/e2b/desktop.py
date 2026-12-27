"""Drive the E2B desktop template as the session's unprivileged Linux user.

The desktop SDK's create() starts X and Xfce as the template user before DeepGym can
lock them down. Use its template and key map, but run its X tools through the session's
privilege drop, with the same deadline as other session commands.
"""

import binascii
import shlex
import string
from collections.abc import Callable

from e2b_desktop.main import KEYS, Sandbox

from deepgym.exceptions import ActionError, AgentReachableError, SandboxUnreachableError
from deepgym.models import Action, decode_screenshot
from deepgym.sandboxes.desktop import DISPLAY, LOCKED, SESSION_PATH, confirm, deadline, lockdown
from deepgym.sandboxes.protocol import ExecResult, SandboxTimeoutError

# Match the reference actions' 1024x768 display. The setup timeout covers both waits.
_START = f"""set -eu
cd "$HOME"
for tool in Xvfb xfce4-session xfwm4 dbus-run-session xdotool scrot; do
  command -v "$tool" >/dev/null || {{ echo "missing $tool"; exit 1; }}
done
setsid Xvfb "$DISPLAY" -screen 0 1024x768x24 -dpi 96 -nolisten tcp </dev/null >/dev/null 2>&1 &
server=$!
until xdotool getdisplaygeometry >/dev/null 2>&1; do kill -0 "$server"; sleep 0.1; done
setsid dbus-run-session -- xfce4-session </dev/null >/dev/null 2>&1 &
session=$!
until pgrep -x -u "$(id -u)" xfwm4 >/dev/null; do kill -0 "$session"; sleep 0.1; done
for process in Xvfb xfce4-session xfwm4; do
  [ "$(ps -C "$process" -o uid= | tr -d ' ' | sort -u)" = "$(id -u)" ] || exit 1
done
echo {LOCKED}
"""

# Keep both the capture and the file read under the agent's uid.
_SCREENSHOT = """set -eu
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
scrot --pointer "$dir/screen.png"
base64 -w0 "$dir/screen.png"
"""

# xdotool type waits up to its --delay between keystrokes, 12 ms unless told otherwise
# (cmd_type.c), and _input doesn't tell it. So a type action gets this much more time per
# character on top of the step's deadline. (xdotool 3, as on Ubuntu 22.04, waits half of it.)
TYPE_DELAY_S = 0.012

_WHEEL = {'up': '4', 'down': '5', 'left': '6', 'right': '7'}
# DeepGym key names not spelled the same way in the SDK.
_KEYS = {
    **KEYS,
    'return': 'Return', 'option': 'Alt_L', 'capslock': 'Caps_Lock',
    'pageup': 'Page_Up', 'pagedown': 'Page_Down',
    **{f'f{i}': f'F{i}' for i in range(13, 25)},
    **{f'num{i}': f'KP_{i}' for i in range(10)},
    'num_plus': 'KP_Add', 'num_minus': 'KP_Subtract', 'num_asterisk': 'KP_Multiply',
    'num_slash': 'KP_Divide', 'num_decimal': 'KP_Decimal', 'num_enter': 'KP_Enter',
    'num_equal': 'KP_Equal',
    '`': 'grave', '-': 'minus', '=': 'equal', '[': 'bracketleft', ']': 'bracketright',
    '\\': 'backslash', ';': 'semicolon', "'": 'apostrophe', ',': 'comma', '.': 'period',
    '/': 'slash',
    **{c: c for c in string.ascii_lowercase + string.digits},
}  # fmt: skip


def _input(action: Action) -> str:
    """Build one xdotool invocation, including the move for clicks on either axis."""
    move = ['mousemove', str(action.x), str(action.y)]
    match action.action_type:
        case 'type':
            if '\0' in action.content:
                raise ActionError('Cannot type a null byte')
            args = ['type', '--', action.content]
        case 'key':
            try:
                chord = '+'.join(_KEYS[k.lower()] for k in action.content.split('+'))
            except KeyError as exc:
                raise ActionError(f'Unknown key {exc}') from exc
            args = ['key', chord]
        case 'move':
            args = move
        case 'click' | 'right_click':
            args = [*move, 'click', '3' if action.action_type == 'right_click' else '1']
        case 'double_click':
            args = [*move, 'click', '--repeat', '2', '1']
        case 'scroll':
            args = [*move, 'click', '--repeat', str(action.amount), _WHEEL[action.content]]
        case 'drag':
            end = ['mousemove', str(action.to_x), str(action.to_y)]
            args = [*move, 'mousedown', '1', *end, 'mouseup', '1']
        case _:
            raise ActionError(f'Unsupported desktop action {action.action_type}')
    return shlex.join(['xdotool', *args])


def _png(output: str) -> str:
    """Return the base64 PNG a screenshot printed.

    Raises:
        SandboxUnreachableError: If it isn't one whole PNG: scrot exited 0 but the capture
            was cut short, or a line it wrote to stderr follows it, as E2B returns a
            command's stdout and then its stderr.
    """
    encoded = output.strip()
    try:
        data = decode_screenshot(encoded)
    except binascii.Error as exc:
        raise SandboxUnreachableError('Invalid E2B screenshot encoding') from exc
    if not data.startswith(b'\x89PNG\r\n\x1a\n') or not data.endswith(b'IEND\xaeB`\x82'):
        raise SandboxUnreachableError('Missing or incomplete E2B screenshot')
    return encoded


class E2BDesktop:
    """Run X, Xfce, screenshots and input as the agent, without a VNC server.

    The agent's own user runs the display, so the agent can break it, as an administrator can
    break a Windows desktop. So a display command that fails or outruns its deadline, or a
    screenshot that prints no whole PNG, raises an :class:`~deepgym.exceptions.AgentReachableError`,
    as a Daytona desktop call does: no verdict while the session starts, and its judged 0
    (``desktop_action_failure``) once the agent's first action is sent. E2B's own failures
    (a connection that failed, a refused key or rate, a sandbox it can't reach) are raised as
    they are, with no verdict. A sandbox that is measured to be broken
    (:class:`~deepgym.exceptions.SandboxUnresponsiveError`) is raised as it is too, and counts as
    one that died: the agent's judged 0 once an action of its has run in it.
    """

    default_template = Sandbox.default_template

    def __init__(self, action_timeout: int, start_timeout: int) -> None:
        self._action_timeout = action_timeout
        self._start_timeout = start_timeout

    def start(
        self, as_agent: str, home: str, path: str, as_root: Callable[[str, float], ExecResult]
    ) -> None:
        """Lock down the template and verify desktop ownership before running setup."""
        confirm('lockdown', as_root(lockdown(as_agent, path), self._start_timeout))
        self._as_root = as_root
        self._agent = (
            f'{as_agent} env -i HOME={shlex.quote(home)} DISPLAY={DISPLAY} '
            f'PATH={SESSION_PATH} LANG=C.UTF-8 /bin/sh -c '
        )
        confirm('startup', as_root(self._agent + shlex.quote(_START), self._start_timeout))

    def _run(self, command: str, limit: float, read: Callable[[str], str] = str) -> str:
        """Run *command* as the agent on its display, for up to *limit* seconds; return what
        *read* makes of its output.

        Raises:
            AgentReachableError: If it fails, outruns its deadline or prints what *read*
                refuses, chained to a :class:`~deepgym.exceptions.SandboxUnreachableError`:
                the display gave no answer, or none to trust, as a Windows drag that outruns
                its deadline gives none.
        """
        try:
            try:
                result = self._as_root(self._agent + shlex.quote(command), limit)
            except SandboxTimeoutError as exc:
                raise SandboxUnreachableError(f'E2B desktop gave no answer in {limit}s') from exc
            if result.exit_code:
                raise SandboxUnreachableError(f'E2B desktop command failed: {result.output}')
            return read(result.output)
        except SandboxUnreachableError as exc:
            raise AgentReachableError(str(exc)) from exc

    def act(self, action: Action, *, timeout: float | None = None) -> None:
        """Send one mouse or keyboard action on the session display; a type action gets
        :data:`TYPE_DELAY_S` more time for each character."""
        typing = len(action.content) * TYPE_DELAY_S if action.action_type == 'type' else 0
        self._run(_input(action), deadline(timeout, self._action_timeout + typing))

    def screenshot(self, *, timeout: float | None = None) -> str:
        """Return a full-resolution base64 PNG and reject an incomplete capture."""
        return self._run(_SCREENSHOT, deadline(timeout, self._action_timeout), _png)
