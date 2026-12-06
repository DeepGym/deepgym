"""Daytona's computer use on a Windows sandbox's desktop (see :class:`WindowsDesktop`)."""

from __future__ import annotations

import string
from contextlib import contextmanager, suppress
from typing import TYPE_CHECKING

from deepgym.exceptions import (
    ActionError,
    SandboxDiedError,
    SandboxError,
    SandboxUnreachableError,
)
from deepgym.sandboxes.daytona.desktop import DaytonaDesktop
from deepgym.sandboxes.protocol import SandboxTimeoutError

if TYPE_CHECKING:
    from collections.abc import Iterator

    from deepgym.models import Action
    from deepgym.sandboxes.daytona.windows import WindowsSandbox

# Daytona's documented key names for press() and hotkey(), case-insensitive, with the aliases
# it documents (daytona.io/docs/en/computer-use, read 2026-10-19; the docstrings of its SDK
# 0.223 name the same). Its Linux daemon refuses any other name; its Windows daemon takes one
# and does nothing (measured 2026-10-19: "foo", "ctrl+foo"), so a Windows desktop refuses it
# here instead, with the names there are.
_KEY_NAMES = frozenset({
    'ctrl', 'alt', 'shift', 'cmd', 'enter', 'escape', 'tab', 'backspace', 'delete', 'space',
    'home', 'end', 'pageup', 'pagedown', 'insert', 'up', 'down', 'left', 'right',
    *(f'f{n}' for n in range(1, 25)), *(f'num{n}' for n in range(10)),
    'num_plus', 'num_minus', 'num_asterisk', 'num_slash', 'num_decimal', 'num_enter',
    'num_equal', 'num_lock', *string.ascii_lowercase, *string.digits, *"`-=[]\\;',./",
    'capslock', 'menu', 'return', 'control', 'command', 'meta', 'win', 'option',
})  # fmt: skip
_KEY_HELP = (
    'key names: ctrl alt shift cmd, enter escape tab backspace delete space, home end pageup '
    'pagedown insert up down left right, f1-f24, num0-num9 num_plus num_minus num_asterisk '
    "num_slash num_decimal num_enter num_equal num_lock, a-z, 0-9, ` - = [ ] \\ ; ' , . /, "
    'capslock menu; join a chord with + (ctrl+s)'
)

# A left drag as the desktop user's own press, 20 moves and release: Daytona's drag reached a
# Windows app with no moves between and drew nothing, and its mouse.down answered 404
# (measured 2026-10-19). Any error stops it with exit 1, so a drag that didn't happen fails.
_DRAG = """$ErrorActionPreference = 'Stop'
Add-Type -Namespace DeepGym -Name Input -MemberDefinition @'
[DllImport("user32.dll")] public static extern bool SetCursorPos(int x, int y);
[DllImport("user32.dll")]
public static extern void mouse_event(uint flags, uint dx, uint dy, uint data, UIntPtr extra);
'@
[void][DeepGym.Input]::SetCursorPos({x}, {y})
Start-Sleep -Milliseconds 150
[DeepGym.Input]::mouse_event(2, 0, 0, 0, [UIntPtr]::Zero)
Start-Sleep -Milliseconds 150
for ($i = 1; $i -le 20; $i++) {{
  $x = [int]({x} + ({to_x} - {x}) * $i / 20)
  $y = [int]({y} + ({to_y} - {y}) * $i / 20)
  [void][DeepGym.Input]::SetCursorPos($x, $y)
  Start-Sleep -Milliseconds 30
}}
Start-Sleep -Milliseconds 150
[DeepGym.Input]::mouse_event(4, 0, 0, 0, [UIntPtr]::Zero)
"""


class WindowsDesktop(DaytonaDesktop):
    """Daytona's computer use on a Windows desktop. It starts with no lockdown (see
    :class:`~deepgym.windows_session.WindowsBackend` for what that leaves open).

    Keys and drags differ from Linux, as measured on Daytona's Windows daemon: it takes an
    unknown key name and does nothing, so one is refused here; it presses a lone key only
    through ``press``; and its drag drew nothing in the app tried, so a drag is the desktop
    user's own press, moves and release, run in its session (see ``_DRAG``).
    """

    _box: WindowsSandbox

    def act(self, action: Action, *, timeout: float | None = None) -> None:
        """Apply a GUI action, as :meth:`DaytonaDesktop.act` does (see :meth:`_recorded`)."""
        with self._recorded():
            super().act(action, timeout=timeout)

    def screenshot(self, *, timeout: float | None = None) -> str:
        """Return the screen, as :meth:`DaytonaDesktop.screenshot` does (see :meth:`_recorded`)."""
        with self._recorded():
            return super().screenshot(timeout=timeout)

    @contextmanager
    def _recorded(self) -> Iterator[None]:
        """Raise, when a call fails with the sandbox evicted or timed out in its queue, what
        Daytona's own records say (see ``DaytonaSandbox._raise_if_stopped``), else what
        failed. A record of a plain stop changes nothing: a Linux desktop call reads no record
        and is judged by what failed (see ``DaytonaDesktop.act`` and ``DaytonaDesktop.screenshot``),
        so a 502 on a stopped sandbox is the provider's there, and here."""
        try:
            yield
        except SandboxError as exc:
            with suppress(SandboxDiedError):
                self._box._raise_if_stopped(exc)
            raise

    def _dispatch(self, action: Action, *, timeout: float | None = None) -> None:
        match action.action_type:
            case 'key':
                self._key(action.content, self._deadline(timeout))
            case 'drag':
                self._drag(action, self._deadline(timeout))
            case _:
                super()._dispatch(action, timeout=timeout)

    def _key(self, chord: str, deadline: float) -> None:
        """Press *chord*, a key name or names joined with +.

        Raises:
            ActionError: If it names a key Daytona doesn't know.
        """
        keys = chord.split('+')
        if unknown := [key for key in keys if key.strip().lower() not in _KEY_NAMES]:
            raise ActionError(f'key {chord!r} rejected: unknown {unknown}; Daytona {_KEY_HELP}')
        keyboard = self._box.computer_use.keyboard
        if len(keys) == 1:
            keyboard.press(chord.strip(), request_timeout=deadline)
        else:
            keyboard.hotkey(chord, request_timeout=deadline)

    def _drag(self, action: Action, deadline: float) -> None:
        """Drag from (x, y) to (to_x, to_y) with the left button, in the desktop session.

        Raises:
            SandboxError: If the drag script fails.
            SandboxUnreachableError: If it doesn't finish in *deadline* seconds: Daytona's
                daemon gave no answer about it, as its own drag call timing out on Linux does.
        """
        points = {'x': action.x, 'y': action.y, 'to_x': action.to_x, 'to_y': action.to_y}
        script = _DRAG.format(**{name: int(value) for name, value in points.items()})
        try:
            done = self._box.run_in_desktop(script, deadline)
        except SandboxTimeoutError as exc:
            raise SandboxUnreachableError(f'The drag did not finish in {deadline}s') from exc
        if done.exit_code:
            raise SandboxError(f'The drag failed: {done.output}')
