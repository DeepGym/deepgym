"""A session's shell as tools for a model: each shell action that the environment allows is one
tool, and each call of it is one Session step."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, NamedTuple

from pydantic import ValidationError

from deepgym.models import Action, MultiTurnEnvironment, Observation, ShellActionType

ToolSpec = tuple[str, str, dict[str, Any]]
"""A tool as a model gets it: its name, its description and the schema of its input."""


class _Tool(NamedTuple):
    name: str
    kind: ShellActionType
    does: str
    takes: dict[str, str]
    """What each argument is. All are text, and the last one is the action's content."""


_RUNS = (
    ' It starts in the working directory, in a new process each time, and is stopped after '
    '{seconds} seconds. You get its exit code and its whole output, so look at a large file in '
    'parts. Let a program that stays in the background print to a file, or the call may wait for '
    'it.'
)
_TOOLS = (
    _Tool('bash', 'bash', f'Run a command with bash.{_RUNS}', {'command': 'The command.'}),
    _Tool('python', 'code', f'Run a Python program.{_RUNS}', {'code': 'The program.'}),
    _Tool(
        'write_file',
        'write_file',
        'Write a text file. It takes the place of one that is there.',
        {'path': 'Its path, relative to the working directory.', 'content': 'All of its text.'},
    ),
)


def _offered(env: MultiTurnEnvironment) -> dict[str, _Tool]:
    """The tools of *env* by name. Bash runs Python too, and without the file that ``code`` leaves
    beside the work, so a model gets only one of the two."""
    allowed = env.allowed_actions - ({'code'} if 'bash' in env.allowed_actions else set())
    return {tool.name: tool for tool in _TOOLS if tool.kind in allowed}


def shell_tools(env: MultiTurnEnvironment) -> list[ToolSpec]:
    """What a model gets to work in the shell of *env*: nothing if it allows no shell action."""
    return [
        (
            name,
            tool.does.format(seconds=env.timeout_per_step),
            {
                'type': 'object',
                'properties': {
                    argument: {'type': 'string', 'description': what}
                    for argument, what in tool.takes.items()
                },
                'required': [*tool.takes],
                'additionalProperties': False,
            },
        )
        for name, tool in _offered(env).items()
    ]


def shell_action(env: MultiTurnEnvironment, name: str, arguments: Mapping[str, object]) -> Action:
    """The step that a model asks for when it calls the tool *name* of *env*.

    Raises:
        ValueError: If there is no such tool, or it does not take these *arguments*.
    """
    offered = _offered(env)
    if (tool := offered.get(name)) is None:
        raise ValueError(f'there is no tool {name!r}, only {", ".join(offered)} and done')
    if arguments.keys() != tool.takes.keys() or not all(
        isinstance(value, str) for value in arguments.values()
    ):
        raise ValueError(f'{name} takes {" and ".join(tool.takes)}, as text, and nothing else')
    *_, content = tool.takes
    try:
        return Action(action_type=tool.kind, content=arguments[content], path=arguments.get('path'))
    except ValidationError as exc:
        raise ValueError(exc.errors()[0]['msg']) from exc


def shell_result(observation: Observation) -> str:
    """What the model gets back of its call: a command's exit code, and all that it printed."""
    code = (observation.metadata or {}).get('exit_code')
    return observation.content if code is None else f'Exit code {code}\n{observation.content}'
