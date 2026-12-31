"""What a build checks and says before it starts the agent's CLI.

The session that follows takes long, and the gate runs at its end. So a build that could not
end in a verdict on this machine says so first, with what to do about it.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from urllib.parse import urlsplit

from deepgym._cli_worker import cli_version_supported, parse_cli_version
from deepgym.agents.versions import SUPPORTED_CLIS
from deepgym.bwrap_help import ON_WINDOWS, bwrap_help
from deepgym.core import DeepGym
from deepgym.factory.build_store import builds_dir
from deepgym.factory.builder_codex import codex_args, in_sandbox, release_needed
from deepgym.factory.builder_credentials import authoring_env
from deepgym.factory.builder_gate import qa_client
from deepgym.factory.builder_path import SYSTEM, is_script_in_front
from deepgym.factory.builder_reads import python_folders, readable_paths, unreadable_paths
from deepgym.factory.builder_sandbox import AgentName
from deepgym.factory.builder_system import system_paths
from deepgym.factory.builds_apart import check_apart
from deepgym.judge import local_isolation_kind
from deepgym.models import Environment, MultiTurnEnvironment
from deepgym.qa.evidence import printable
from deepgym.qa.mutants import judge_stays_offline
from deepgym.worker_pool import in_thread

_PLAIN = MultiTurnEnvironment(task='')
"""An environment that asks nothing of a sandbox of its own."""
_PLACES = (
    '--mode docker',
    '--mode e2b or --mode modal (cloud sandboxes, each with its SDK and a key)',
    '--mode local --unsafe-local-qa (this machine, as your user)',
)
"""Where the gate can run and try broken versions of any answer."""
UNSAFE_LOCAL_QA = (
    'WARNING: with --unsafe-local-qa, what the agent writes (the grader, and the actions of a '
    "multi-turn gym) runs on this machine as your user, outside the agent's sandbox. It can read "
    'and change your files, your logins included.'
)
TO_WATCH = 'To watch it, run deepgym console in another terminal.'
_LABELS: dict[AgentName, str] = {'claude': 'Claude Code', 'codex': 'Codex'}
_INSTALL: dict[AgentName, str] = {
    # npm 12 runs no install script unasked, and Claude Code's puts the program in place.
    'claude': 'npm install -g @anthropic-ai/claude-code --allow-scripts=@anthropic-ai/claude-code',
    'codex': 'npm install -g @openai/codex',
}
"""How to get a CLI that a build can start, whatever is there now."""
_ERROR = re.compile(r'\w*error: ', re.IGNORECASE)


class NotReadyError(ValueError):
    """Something the build needs does not work on this machine, so it started no CLI."""


def check_system() -> None:
    """Refuse Windows, where no build can start. A build asks this before anything else.

    Raises:
        NotReadyError: With what to do there.
    """
    if sys.platform == 'win32':
        raise NotReadyError(f'A build needs macOS or Linux. {ON_WINDOWS}.')


def check_ready(agent: AgentName, mode: str, image: str | None = None) -> str:
    """Make sure that the *agent*'s sandbox can start here and that the gate can run with *mode*,
    in a sandbox that really starts: from *image*, if there is one.

    Returns:
        What the gate cannot decide with *mode*, for the person and the agent, or ''.

    Raises:
        NotReadyError: With what is missing and the ways out.
        AgentRefusedError: If the folder of all builds is in one that every agent reads, such as
            that of this Python (:func:`~deepgym.factory.builds_apart.check_apart`).
    """
    for folder in (sys.prefix, sys.base_prefix, *system_paths()):
        check_apart(folder)
    if agent == 'claude' and sys.platform == 'linux':
        check_claude_sandbox()
    if mode == 'local' and local_isolation_kind() == 'none':
        raise NotReadyError(
            f'--mode local needs a sandbox for the answers it grades, and none works here. '
            f'{bwrap_help()}, or {_elsewhere(mode)}'
        )
    try:
        client = qa_client(mode)
        if mode != 'local':
            loads = ' The first time it loads an image.' if mode in ('docker', 'apple') else ''
            print(f'Trying {mode}, where the gym will be checked.{loads}', flush=True)
            in_thread(client.try_provider, _PLAIN.model_copy(update={'image': image}))
            if image:
                _try_image(client, image)
    except Exception as exc:
        why = str(exc).rstrip('.') or type(exc).__name__
        raise NotReadyError(
            f'This build checks its gym with --mode {mode}, which does not work here: {why}. '
            f'Fix that, or {_elsewhere(mode)}'
        ) from exc
    if not judge_stays_offline(mode):
        return (
            f'With --mode {mode} only a multi-turn gym that writes data files gets a verdict: '
            'the gate cannot try broken versions of any other answer there.'
        )
    return ''


def _try_image(client: DeepGym, image: str) -> None:
    """Grade an answer in *image*, as the gate will.

    Raises:
        ValueError: If that gets no verdict.
    """
    print(f'Trying the image {image}.', flush=True)
    env = Environment(task='', verifier_code='return 1.0', image=image)
    run = in_thread(client.run, env, '')
    if not run.has_verdict:
        raise ValueError(f'nothing can be graded in the image {image}: {run.output.strip()}')


def check_cli(agent: AgentName, binary: str, source: str) -> str:
    """Start the CLI *binary* as a build from *source* starts it, before anybody waits for it: in
    a build's environment for its version, and Codex also for one command in the sandbox of its
    agent's commands. Claude Code runs none there without a session.

    Returns:
        What it says its version is.

    Raises:
        NotReadyError: With what it said and what to do.
    """
    cli = SUPPORTED_CLIS['anthropic' if agent == 'claude' else 'openai']
    label, install = _LABELS[agent], _INSTALL[agent]
    if is_script_in_front(Path(binary)):
        raise NotReadyError(
            f'{cli.command} on your PATH is a script, {binary}. DeepGym starts {label} itself, '
            'because what a script adds could open its sandbox. Put the folder of the real '
            f'{cli.command} first on your PATH, or install one with {install} and put that one '
            'first.'
        )
    another = (
        f'This one is {binary}. Install another with {install}, and put it first on your PATH.'
    )
    builds = builds_dir()
    try:
        builds.mkdir(mode=0o700, parents=True, exist_ok=True)
        trial = tempfile.TemporaryDirectory(prefix='check-', dir=builds, ignore_cleanup_errors=True)
    except OSError as exc:
        raise NotReadyError(f'DeepGym cannot write in {builds}: {exc}') from exc
    with trial as folder:
        workspace, home = Path(folder, 'workspace'), Path(folder, 'home')
        workspace.mkdir()
        home.mkdir()
        try:
            env = authoring_env(agent, workspace, home, {}, binary)
        except ValueError as exc:
            raise NotReadyError(str(exc)) from exc
        works, version = _tried([binary, '--version'], workspace, env)
        # mise and volta put links to themselves on PATH, and volta's starts nothing in a build.
        # With volta, npm install -g only makes its link again.
        if Path(binary).name == 'volta-shim' or (works and cli.command not in version.lower()):
            raise NotReadyError(
                f'{cli.command} on your PATH leads to {binary}, which is not {label}: it says '
                f'{version}. Put the folder of the real {cli.command} first on your PATH. To find '
                f'it, run mise which {cli.command} or volta which {cli.command}. If node is such a '
                'link too, do the same for node.'
            )
        if not works:
            raise NotReadyError(
                f'{label} does not start. DeepGym gives it a PATH and a home of its own, so it may '
                f'still start in your terminal. It says: {version}. {another}'
            )
        if agent == 'codex':
            if needed := release_needed(source, version):
                raise NotReadyError(
                    f'A build from an address needs Codex {needed} or later, not {version}. '
                    f'{another} Or download the source yourself and give the build the folder.'
                )
            readable = readable_paths(workspace, home, source, None, binary, env)
            closed = unreadable_paths(home, binary)
            args = codex_args(source, home, (*readable, *python_folders()), closed)
            _check_codex_sandbox(binary, args, workspace, env, another)
    return version


def _check_codex_sandbox(
    binary: str, args: Sequence[str], workspace: Path, env: Mapping[str, str], another: str
) -> None:
    """Refuse a Codex whose sandbox, as the *args* of a build give it, does not start the
    ``deepgym`` that its agent needs. *another* says which Codex this is and how to get another.

    Raises:
        NotReadyError: With what it said and what to do.
    """

    def runs(*command: str) -> tuple[bool, str]:
        return _tried([binary, *in_sandbox(args, workspace, *command)], workspace, env)

    works, said = runs('deepgym', '--version')
    if works:
        return
    if runs('true')[0]:
        raise NotReadyError(
            "The agent needs deepgym in Codex's sandbox, and it does not start there. It says: "
            f'{said}. Install DeepGym into an environment that python3 -m venv makes.'
        )
    no_bwrap = sys.platform == 'linux' and local_isolation_kind() == 'none'
    raise NotReadyError(
        'Codex starts, but the commands of its agent do not start in its sandbox. It says: '
        f'{said}. {f"{bwrap_help()}." if no_bwrap else another}'
    )


def _tried(argv: Sequence[str], folder: Path, env: Mapping[str, str]) -> tuple[bool, str]:
    """Whether *argv* works in *folder* with *env* alone, and the last line it prints, or if it
    fails the first one that names an error: Node prints a stack and its own version after that."""
    try:
        done = subprocess.run(
            argv, cwd=folder, env=env, stdin=subprocess.DEVNULL, capture_output=True, check=False
        )
    except OSError as exc:
        return False, str(exc)
    printed = (done.stderr + done.stdout).decode(errors='replace').split('\n')
    lines = [line.strip() for line in printed if line.strip()] or ['nothing']
    works = done.returncode == 0
    wrong = [] if works else list(filter(_ERROR.match, lines))
    return works, printable((wrong or lines[-1:])[0]).rstrip('.')


def check_claude(banner: str) -> None:
    """Refuse a Claude Code older than the one DeepGym supports. An older release may not know the
    settings that keep every command in the sandbox, and the login out of it. *banner* is what it
    says its version is.

    Raises:
        NotReadyError: With the version it needs.
    """
    oldest = SUPPORTED_CLIS['anthropic'].version
    version = parse_cli_version(banner)
    if version is None or not cli_version_supported(version, oldest):
        raise NotReadyError(
            f'DeepGym needs Claude Code {oldest} or a later 2.x, which keeps every command in its '
            f'sandbox. This one says {banner!r}. Update it with claude update.'
        )


def _elsewhere(mode: str) -> str:
    """The other places to check the gym, as the end of a sentence."""
    others = (place for place in _PLACES if f'--mode {mode}' not in place)
    return f'start a build that checks it elsewhere: {", or ".join(others)}.'


def check_claude_sandbox() -> None:
    """Refuse a Linux host where Claude Code's own sandbox cannot start: with the build's
    settings, Claude Code would end there. It finds both programs on the PATH a build gives it.

    Raises:
        NotReadyError: With the packages to install, or that ``bwrap`` is not let run.
    """
    packages = {'bwrap': 'bubblewrap', 'socat': 'socat'}
    folders = os.pathsep.join(SYSTEM)
    missing = [
        name for program, name in packages.items() if not shutil.which(program, path=folders)
    ]
    if missing:
        raise NotReadyError(
            f"Claude Code's sandbox needs {' and '.join(missing)} on Linux. Install "
            f'{"it" if len(missing) == 1 else "them"} first, with sudo apt update && sudo apt '
            f'install {" ".join(missing)} on Debian or Ubuntu.'
        )
    if local_isolation_kind() != 'bwrap':
        raise NotReadyError(f'Claude Code cannot confine its commands here. {bwrap_help()}.')


def start_note(
    agent: AgentName, source: str, headless: bool, limits: str, *, repair: bool = False
) -> str:
    """What the person should know before the CLI starts: how long that takes, where the model is
    named, what it asks and does without asking, when the gate starts, and how to leave a build
    alone or watch one. *limits* is what :func:`check_ready` returned. In a *repair* it reads no
    source."""
    label = _LABELS[agent]
    does, reads = 'writes the gym', "the build's workspace, your source"
    took = 'Builds with Claude Code took us 8 to 76 minutes, most of them under half an hour.'
    if repair:
        does, reads = 'repairs the verifier in a copy of the gym', "the build's workspace"
        took = 'Repairs with Claude Code took us 8 to 43 minutes.'
    if limits:
        limits += ' For any other gym, stop here and use --mode docker, e2b or modal.\n'
    if headless:
        # Claude Code names the model once it runs (see Session). No event of Codex does.
        model = ', with its default model' if agent == 'codex' else ''
        return f'{limits}{label} {does} now, on its own{model}. {took} {TO_WATCH}'
    host = urlsplit(source).hostname
    network = f'reach only {host}' if host else 'reach no network'
    return (
        f'{limits}{label} opens now and {does}. {took}\n'
        'First it asks for a color theme, whether to use your API key if you have set one, and '
        'whether you trust the folder. Choose Yes for the key and the folder: No is marked both '
        'times. Its security notes in between wait for Enter.\n'
        'After that the top of its screen names the model, and it runs commands without asking. '
        f'They can read only {reads} and the programs they run on, write only in the workspace and '
        f'{network}.\n'
        'When it says that it is done, type /exit. The gym is checked after that, not before.\n'
        'Press Enter to start it. Ctrl-C stops the build; with --headless it needs nobody.'
    )


def wait_for_enter() -> None:
    """Give the person at a terminal the time to read :func:`start_note`: the CLI's first screen
    pushes it away."""
    if sys.stdin.isatty():
        sys.stdin.readline()
