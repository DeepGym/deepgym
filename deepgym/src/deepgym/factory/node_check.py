"""Say before a build starts that its commands get no Node, if this machine has one."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from deepgym.factory.build_store import builds_dir
from deepgym.factory.builder_credentials import authoring_env
from deepgym.factory.builder_path import programs
from deepgym.factory.builder_sandbox import AgentName
from deepgym.factory.cli_trial import in_codex
from deepgym.factory.second_ai import BlindSession
from deepgym.factory.second_ai_probe import MADE_UP
from deepgym.factory.stand_in_model import run_claude
from deepgym.qa.evidence import first_line, printable


def check_node(agent: AgentName, binary: str) -> None:
    """Say so if this machine has a ``node`` on PATH and the commands of a build with the CLI
    *binary* of *agent* can start none, as one can need files that stay closed. Few gyms need
    Node, so that stops no build."""
    found = shutil.which('node')
    if not found or not (said := _said(agent, binary)):
        return
    why = f' It says: {said}.' if 'node' in programs(binary) else ''
    print(
        f'The agent gets no Node: {found} does not start in a build.{why} If your gym needs it, '
        'stop here and put the folder of another one first on your PATH, such as one from '
        'nodejs.org or nvm.',
        flush=True,
    )


def _said(agent: AgentName, binary: str) -> str:
    """What Node says where the *agent*'s commands run, or '' if it starts there."""
    builds = builds_dir()
    trial = tempfile.TemporaryDirectory(prefix='check-', dir=builds, ignore_cleanup_errors=True)
    with trial as folder:
        workspace, home = Path(folder, 'workspace'), Path(folder, 'home')
        workspace.mkdir()
        home.mkdir()
        if agent == 'codex':
            env = authoring_env(agent, workspace, home, {}, binary)
            starts, said = in_codex(binary, str(workspace), workspace, home, env)('node', '-p', '1')
            return '' if starts else said
        # Claude Code runs no command without a session, so a model of our own asks for this one.
        order = 'Bash', {'command': 'node -p 1 >said 2>&1 && rm said', 'description': 'Try Node'}
        with BlindSession(binary, MADE_UP, workspace, home).locked(MADE_UP) as (argv, env):
            run_claude([*argv, '--', 'Go on.'], workspace, env, order, check=False)
        if not (kept := workspace / 'said').exists():
            return ''
        return printable(first_line(kept.read_text(errors='replace'))).rstrip('.') or 'nothing'
