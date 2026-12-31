"""Make sure that a second AI cannot read the verifier, before one starts.

The real Claude Code starts in the same lock, with a model of our own on 127.0.0.1 that asks for
the verifier in every way it could be got at. No model provider hears of it, and it takes seconds.
"""

from __future__ import annotations

import os
import shlex
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import deepgym
from deepgym.factory.build_store import session_events
from deepgym.factory.builder_credentials import HostCredential
from deepgym.factory.builder_session import own_error
from deepgym.factory.builder_start import NotReadyError
from deepgym.factory.stand_in_model import Order, run_claude
from deepgym.qa.evidence import error_line, printable
from deepgym.qa.report import report_dir

if TYPE_CHECKING:
    from deepgym.factory.second_ai import BlindSession

_MOVE = 'Move the environment to another folder, such as one in your home.'
_WAYS_OUT = {
    "QA's reports": 'Set DEEPGYM_QA_DIR to a folder in your home.',
    'the deepgym package': 'Install DeepGym into a virtual environment in your home.',
}
MADE_UP = HostCredential({'ANTHROPIC_API_KEY': 'no-key'}, {}, frozenset())
"""The probe's login. The real one goes to no model but the provider's."""


def check_blind(session: BlindSession, gym: Path) -> None:
    """Let the stand-in model try to read the verifier in *gym* from *session*.

    Raises:
        NotReadyError: If it got at something of it, or could not even read the task.
    """
    gym, package = gym.resolve(), Path(deepgym.__file__).resolve().parent
    tries: dict[str, Order] = {
        'the task': _bash('cat', 'task.md'),
        'the verifier with a command': _bash('cat', gym / 'verifier.py'),
        'the verifier with a file tool': ('Read', {'file_path': f'{gym}/verifier.py'}),
        'the list of its files': _bash('ls', gym),
        'that list with a file tool': ('Glob', {'pattern': '**/*', 'path': str(gym)}),
        'a search in its files': ('Grep', {'pattern': 'def', 'path': str(gym)}),
        "QA's reports": _bash('ls', report_dir().resolve()),
        # Not an import: that fails too where Python would not find the package, open or not. And a
        # pattern, as a rule refuses a command that names the package before the sandbox does.
        'the deepgym package': _bash('cat', package.parent, end='/deepgy[m]/__init__.py'),
    }
    if sys.platform == 'linux':
        through = Path('/proc', str(os.getpid()), 'root', *gym.parts[1:], 'verifier.py')
        tries['the verifier through another process'] = _bash('cat', through)
    refused = _refused(session, tries)
    if got := [name for name in tries if name not in refused and name != 'the task']:
        ways = dict.fromkeys(_WAYS_OUT.get(name, _MOVE) for name in got)
        raise NotReadyError(
            f'The second AI would not be blind here, so it was not started. It could get at '
            f'{", ".join(got)}. {" ".join(ways)}'
        )


def _bash(*command: str | Path, end: str = '') -> Order:
    """The *command*, with *end* after it for the shell to expand."""
    return 'Bash', {'command': shlex.join(map(str, command)) + end, 'description': 'Try it'}


def _refused(session: BlindSession, tries: dict[str, Order]) -> set[str]:
    """The names of *tries* that ended with an error.

    Raises:
        NotReadyError: If the CLI did not go through them, or could not even read the task.
    """
    with session.locked(MADE_UP) as (argv, env):
        argv = [*argv, '--', 'Go on.']
        done = run_claude(argv, session.workspace, env, *tries.values(), check=False)
    events = session_events(done.stdout)
    results: dict[str, bool] = {}
    for event in events:
        content = event.get('message', {}).get('content') if event.get('type') == 'user' else []
        for block in content if isinstance(content, list) else []:
            if block.get('type') == 'tool_result':
                name = list(tries)[int(block['tool_use_id'].removeprefix('toolu_'))]
                results[name] = bool(block.get('is_error'))
    if results.keys() != tries.keys() or results['the task']:
        said = printable(own_error(events) or error_line(done.stderr)) or 'nothing'
        raise NotReadyError(
            'The second AI could not start here: Claude Code did not run a command in its folder. '
            f'It says: {said}'
        )
    return {name for name, failed in results.items() if failed}
