"""Launch a local authoring CLI and gate the single gym it leaves in the workspace."""

from __future__ import annotations

import ipaddress
import re
import shutil
import signal
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

from deepgym.agents.versions import SUPPORTED_CLIS
from deepgym.factory.build_record import EXIT_INTERRUPTED, BuildRecord
from deepgym.factory.build_store import BuildLog, new_build_id
from deepgym.factory.builder_credentials import (
    authoring_env,
    host_credential,
    remove_left_logins,
    signed_in,
    trace_scrubber,
)
from deepgym.factory.builder_gate import deliver, gate_build
from deepgym.factory.builder_git import git_prompt, source_history
from deepgym.factory.builder_preview import preview_channel, validate_preview_mode
from deepgym.factory.builder_process import run_cli
from deepgym.factory.builder_reads import python_folders, readable_paths, unreadable_paths
from deepgym.factory.builder_sandbox import (
    CURL,
    AgentName,
    check_agent,
    check_source,
    claude_command_notes,
    sandbox_args,
    source_origin,
)
from deepgym.factory.builder_session import Session
from deepgym.qa import QAReport, format_table, write_report
from deepgym.registry import load_environment_dir
from deepgym.traces.schema import environment_sha256

_GUIDE = Path(__file__).with_name('authoring.md')
_LABEL = re.compile(r'(?!-)[a-z0-9-]{1,63}(?<!-)')
# How an agent CLI ends when it is interrupted: killed by SIGINT, or exiting for one itself.
_INTERRUPTED_EXITS = (-signal.SIGINT, EXIT_INTERRUPTED)


def _host(host: str) -> bool:
    """Whether *host* is a DNS name or a literal IP address: no wildcard or numeric shorthand.

    A top label starting with a letter rules out forms resolvers read as IPs (0x7f000001).
    """
    try:
        return '%' not in str(ipaddress.ip_address(host))
    except ValueError:
        labels = host.split('.')
        top = labels[-1][:1]
        return len(host) <= 253 and top.isalpha() and all(map(_LABEL.fullmatch, labels))


def _source(source: str) -> str:
    """Keep a web source intact or resolve a local source before changing directories."""
    try:
        url = urlsplit(source)
        if url.scheme in {'http', 'https'}:
            # The host goes into the agent's network allowlists, so it must name one host.
            if (
                '@' in url.netloc
                or not _host(url.hostname or '')
                or any(c.isspace() for c in url.netloc)
            ):
                raise ValueError
            _ = url.port  # Validate the port before launching the CLI.
            return source
        if not source:
            raise ValueError
        path = Path(source).expanduser().resolve(strict=True)
        if path.is_dir() or path.is_file():
            return str(path)
    except (OSError, RuntimeError, ValueError):
        pass
    raise ValueError(
        'Invalid source. Supply an existing file or directory, or an HTTP(S) URL with a '
        'host name or IP address and no user info.'
    )


def _workspace(source: str, out: Path | None) -> Path:
    """Create an empty workspace outside the source, including when the source is cwd."""
    local = None if urlsplit(source).scheme in {'http', 'https'} else Path(source)
    parent = Path.cwd()
    if out is None:
        if local and parent.is_relative_to(local):
            parent = local.parent
            if parent == local:
                raise ValueError('Choose a source below the filesystem root or on another volume.')
        return Path(tempfile.mkdtemp(prefix='deepgym-build-', dir=parent))
    workspace = out.expanduser().absolute()
    if local and workspace.resolve().is_relative_to(local):
        raise ValueError('--out must be outside the source. Choose a new sibling directory.')
    try:
        workspace.mkdir(parents=True, mode=0o700)
    except OSError as exc:
        raise ValueError(
            f'Cannot create --out {workspace}. Choose a new, writable directory.'
        ) from exc
    return workspace.resolve()


def _only_gym(envs: Path) -> Path:
    """Return the one gym folder the agent left under *envs*.

    Raises:
        ValueError: If there is not exactly one, or it is a symlink.
    """
    if envs.is_symlink() or not envs.is_dir():
        raise ValueError(f'Expected a directory at {envs}. QA did not run.')
    gyms = [p for p in envs.iterdir() if p.is_dir()]
    if len(gyms) != 1:
        raise ValueError(
            f'Expected one gym directory under {envs}, found {len(gyms)}. QA did not run.'
        )
    gym = gyms[0]
    if gym.is_symlink():
        raise ValueError(f'The gym at {gym} is a symlink. QA needs a self-contained folder.')
    return gym


def _environment_hash(gym: Path) -> str | None:
    """Return the hash a run or a trace of the gym at *gym* carries, or None if it cannot load."""
    try:
        return environment_sha256(load_environment_dir(gym))
    except (OSError, ValueError):
        return None


def build(
    source: str,
    agent: AgentName,
    out: Path | None,
    *,
    headless: bool,
    mode: str,
    unsafe_local_qa: bool = False,
) -> QAReport:
    """Create a fresh workspace, run the selected CLI and print the gym path and QA verdict.

    The build keeps a record of itself as it runs, for the DeepGym UI to show.

    Raises:
        KeyboardInterrupt: If the CLI ended on an interrupt, as when Ctrl-C stops the build.
    """
    check_agent(agent, headless)
    validate_preview_mode(mode, unsafe_local_qa)  # Before the workspace exists.
    source = _source(source)
    check_source(agent, source)
    executable = SUPPORTED_CLIS['anthropic' if agent == 'claude' else 'openai'].command
    binary = shutil.which(executable)
    if not binary:
        raise ValueError(f'{executable} is not on PATH. Install and sign in to the CLI first.')
    credential = host_credential(agent)
    remove_left_logins()
    build_id = new_build_id()
    workspace = _workspace(source, out)
    print(f'Workspace: {workspace}', flush=True)
    envs = workspace / 'envs'
    envs.mkdir()
    guide_name = 'CLAUDE.md' if agent == 'claude' else 'AGENTS.md'
    guide = _GUIDE.read_text(encoding='utf-8')
    (workspace / guide_name).write_text(guide, encoding='utf-8')
    remote = urlsplit(source).scheme in {'http', 'https'}
    scrub = trace_scrubber(source, credential)
    shown_source = scrub([source])[0]
    record = BuildRecord(
        id=build_id,
        source=shown_source,
        source_redacted=shown_source != source,
        agent=agent,
        headless=headless,
        mode=mode,
        unsafe_local_qa=unsafe_local_qa,
        guide=guide_name,
        workspace=str(workspace),
        started_at=datetime.now(timezone.utc),
    )
    with BuildLog.start(record, scrub) as log:
        home = log.agent_home()
        child_env = authoring_env(agent, workspace, home, credential.env, binary)
        session = Session(log, scrub) if headless else None
        # The history copy lives only while the CLI runs. The sandboxed CLI cannot reach a QA
        # backend, so in both modes its QA requests go to this process through the channel.
        with (
            source_history(source, remote) as history,
            preview_channel(workspace, mode, unsafe_local_qa=unsafe_local_qa) as channel,
        ):
            prompt = (
                f'Read {guide_name}. Build one gym under envs/ from this source: {source!r}. '
                f'Run deepgym qa envs/<name> --mode {mode} for every QA check.'
                + git_prompt(history, remote)
            )
            if remote:
                origin = source_origin(source)
                prompt += (
                    f' You can reach only {origin}/: to copy from it, use git clone -- URL '
                    f'or {CURL} -- URL with a URL that starts there.'
                )
            if agent == 'claude':
                prompt += claude_command_notes(source)
            readable = readable_paths(workspace, home, source, history, binary, child_env)
            if agent == 'codex':  # Claude Code follows a link's own entry, Codex does not.
                readable += python_folders()
            argv = [
                str(Path(binary).absolute()),
                *sandbox_args(
                    agent, source, mode, history, headless, home, readable, unreadable_paths(home)
                ),
            ]
            if agent == 'claude':
                argv.extend(['--effort', 'max'])
            else:
                argv.extend(['-c', 'model_reasoning_effort="ultra"'])
            argv.extend(['--', prompt])
            started = datetime.now(timezone.utc)
            child_env['DEEPGYM_BUILD_CHANNEL'] = channel
            on_line = session.line if session else None
            # A login file is written last, and kept only while the CLI runs.
            result = run_cli(
                argv,
                workspace,
                child_env,
                headless=headless,
                on_line=on_line,
                while_running=signed_in(home, credential),
            )
        if session:
            session.store(result, started, prompt, source, guide)
        if result.returncode in _INTERRUPTED_EXITS:
            # Ctrl-C in an interactive build reaches only the CLI, which has the terminal,
            # so its ending on an interrupt is the build being stopped.
            raise KeyboardInterrupt
        if result.returncode:
            ending = f'{agent} exited with code {result.returncode}. QA did not run.'
            raise ValueError(' '.join(filter(None, (ending, credential.renew))))
        gym = _only_gym(envs)
        log.update(gym=gym.name)
        delivered = deliver(workspace, gym.name)
        print(f'Gym: {delivered}', flush=True)
        log.update(gym_path=str(delivered))
        report = gate_build(delivered, mode, delivered.parent.parent / 'SOURCE.md')
        # Recorded first, so an error saving the report leaves the gate's own status.
        log.gated(report, _environment_hash(delivered))
        # Saved as `deepgym qa FOLDER` saves a folder's report: by the folder that was tested.
        write_report(report.model_copy(update={'folder': str(delivered.resolve())}))
        print(format_table([report]))
    return report
