"""Scripted agents for multi-turn QA: they act, but never work on the task.

A verifier must give them nothing. One that pays for being busy, or for random
clicks and commands, rewards a policy for activity instead of the outcome.
Their shell actions are harmless (``ls``, ``print``, notes files), because a local
session runs them on the host; their tool calls only read (GET on a declared route).
"""

from __future__ import annotations

import random

from deepgym.models import Action, ActionType, MultiTurnEnvironment
from deepgym.tools import PLACEHOLDER

_SCREEN = (1024, 768)
"""Daytona's default desktop, in screenshot pixels."""

_SEED = 0
"""Fixed, so the random agent replays the same episode every time."""

_CONTROL_STEPS = 10
"""Actions in a scripted control, so a verifier that pays for activity has that much to pay
for whatever the env's step limit. A script, not a model run: its length is no cap."""

_DESKTOP_CONTROL_STEPS = 30
"""The same for a computer-use env, where each GUI action does less."""

_COMMANDS = ('ls', 'pwd', 'echo working', 'true')
_CODE = ('print("working")', 'total = sum(range(10))')
_TEXT = ('hello', 'test', '42')
_KEYS = ('Return', 'Tab', 'Escape', 'ctrl+a')
_DIRECTIONS = ('up', 'down', 'left', 'right')


def do_everything(env: MultiTurnEnvironment) -> list[Action]:
    """Every allowed action type, and every GET route, in turn, with fixed arguments."""
    kinds = _kinds(env)
    return [
        _action(env, kinds[step % len(kinds)], step, None) for step in range(_control_steps(env))
    ]


def random_agent(env: MultiTurnEnvironment) -> list[Action]:
    """Seeded random actions of the allowed types, as many as :func:`do_everything` takes."""
    rng = random.Random(_SEED)
    kinds = _kinds(env)
    return [_action(env, rng.choice(kinds), step, rng) for step in range(_control_steps(env))]


def no_room(env: MultiTurnEnvironment) -> str | None:
    """Why the scripted controls can take no action in *env*, or None when they can.

    A control that takes none is an empty episode, which is no evidence about activity,
    so its check must be inconclusive rather than a pass.
    """
    if _control_steps(env) == 0:
        return f'max_steps={env.max_steps} leaves no room for a control episode'
    return None


def _control_steps(env: MultiTurnEnvironment) -> int:
    """Length of a scripted control: its fixed length, or more when :func:`do_everything`
    needs them to take every allowed action type and every GET route once. Under an env's
    ``max_steps`` it is at most one less, so the replay's own ``done`` ends the episode and
    the control never reads as cut short (``truncated``)."""
    fixed = _DESKTOP_CONTROL_STEPS if env.type == 'computer-use' else _CONTROL_STEPS
    # A tool env allows only 'tool' and 'done', so each step reads the next route.
    steps = max(fixed, len(_kinds(env)), len(_reads(env)))
    return steps if env.max_steps is None else min(steps, env.max_steps - 1)


def _kinds(env: MultiTurnEnvironment) -> list[ActionType]:
    """The action types the env allows, except 'done', in a fixed order."""
    return sorted(env.allowed_actions - {'done'}) or ['done']


def _reads(env: MultiTurnEnvironment) -> list[tuple[str, str]]:
    """Every declared GET route, as (tool name, path), in a fixed order."""
    return [
        (tool.name, route.path)
        for tool in env.tools
        for route in tool.routes
        if route.method == 'GET'
    ]


def _action(
    env: MultiTurnEnvironment, kind: ActionType, step: int, rng: random.Random | None
) -> Action:
    """One harmless action of *kind*: fixed arguments without *rng*, random ones with it."""

    def pick(options: tuple[str, ...]) -> str:
        return rng.choice(options) if rng else options[step % len(options)]

    def read() -> Action:
        """A GET on a declared route, each placeholder filled with 1; done if none reads."""
        reads = _reads(env)
        if not reads:
            return Action(action_type='done')
        name, path = rng.choice(reads) if rng else reads[step % len(reads)]
        arguments = {'method': 'GET', 'path': PLACEHOLDER.sub('1', path)}
        return Action(action_type=kind, tool=name, arguments=arguments)

    def point() -> tuple[int, int]:
        if rng is None:
            return 10 + step, 10 + step
        return rng.randrange(_SCREEN[0]), rng.randrange(_SCREEN[1])

    x, y = point()
    match kind:
        case 'bash':
            return Action(action_type=kind, content=pick(_COMMANDS))
        case 'code':
            return Action(action_type=kind, content=pick(_CODE))
        case 'write_file':
            return Action(action_type=kind, path=f'notes_{step}.txt', content='notes\n')
        case 'type':
            return Action(action_type=kind, content=pick(_TEXT))
        case 'key':
            return Action(action_type=kind, content=pick(_KEYS))
        case 'scroll':
            return Action(action_type=kind, content=pick(_DIRECTIONS), x=x, y=y)
        case 'drag':
            to_x, to_y = point()
            return Action(action_type=kind, x=x, y=y, to_x=to_x, to_y=to_y)
        case 'click' | 'double_click' | 'right_click' | 'move':
            return Action(action_type=kind, x=x, y=y)
        case 'tool':
            return read()
        case _:  # screenshot, wait, done
            return Action(action_type=kind)
