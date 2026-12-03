"""Launch a local authoring CLI and gate the single gym it leaves in the workspace."""

from __future__ import annotations

import ipaddress
import json
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

from pydantic import JsonValue

from deepgym import __version__
from deepgym.agents.versions import SUPPORTED_CLIS
from deepgym.console import record_episode
from deepgym.factory.builder_credentials import authoring_env, trace_scrubber
from deepgym.factory.builder_gate import deliver, gate_build
from deepgym.factory.builder_git import git_prompt, source_history
from deepgym.factory.builder_preview import preview_channel, validate_preview_mode
from deepgym.factory.builder_process import run_cli
from deepgym.factory.builder_sandbox import AgentName, check_agent, sandbox_args
from deepgym.models import Action, MultiTurnEnvironment, Observation
from deepgym.qa import QAReport, format_table, write_report
from deepgym.redaction import Scrub, redact_json
from deepgym.traces import AgentMeta, EnvFingerprint, Provenance, Trace, TraceStep
from deepgym.traces.checkout import deepgym_checkout

_GUIDE = Path(__file__).with_name('authoring.md')
_LABEL = re.compile(r'(?!-)[a-z0-9-]{1,63}(?<!-)')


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


def _record(
    agent: AgentName,
    env: MultiTurnEnvironment,
    initial: Observation,
    argv: list[str],
    result: subprocess.CompletedProcess[str],
    started: datetime,
    finished: datetime,
    scrub: Scrub,
) -> None:
    """Store every headless stdout event as one ungraded CLI action for console replay."""
    events: list[JsonValue] = []
    for line in result.stdout.split('\n'):
        if not line:
            continue
        try:
            event = json.loads(line)
        except ValueError:
            event = None
        events.append(event if isinstance(event, dict) else {'stdout': line})
    commit, dirty = deepgym_checkout()
    outcome = f'{agent} exited with code {result.returncode}'
    trace = Trace(
        trace_id=uuid4().hex,
        task=env.task,
        provenance=Provenance(
            env=EnvFingerprint.of(env),
            agent=AgentMeta(name=agent),
            provider='local',
            deepgym_version=__version__,
            deepgym_commit=commit,
            deepgym_dirty=dirty,
            started_at=started,
        ),
        initial_observation=initial,
        steps=(
            TraceStep(
                index=1,
                action=Action(
                    action_type='cli',
                    content=shlex.join(scrub(argv)),
                    events=redact_json(events, scrub),
                ),
                observation=Observation(step=1, done=True, content=outcome),
                timestamp=started,
                duration_ms=(finished - started).total_seconds() * 1000,
            ),
        ),
        finished_at=finished,
        usage_complete=False,
        error=outcome if result.returncode else None,
    )
    record_episode(trace)
    print(f'Authoring trace: {trace.trace_id}')


def build(
    source: str,
    agent: AgentName,
    out: Path | None,
    *,
    headless: bool,
    mode: str,
    unsafe_local_qa: bool = False,
) -> QAReport:
    """Create a fresh workspace, run the selected CLI and print the gym path and QA verdict."""
    check_agent(agent, headless)
    validate_preview_mode(mode, unsafe_local_qa)  # Before the workspace exists.
    source = _source(source)
    executable = SUPPORTED_CLIS['anthropic' if agent == 'claude' else 'openai'].command
    binary = shutil.which(executable)
    if not binary:
        raise ValueError(f'{executable} is not on PATH. Install and sign in to the CLI first.')
    workspace = _workspace(source, out)
    print(f'Workspace: {workspace}', flush=True)
    envs = workspace / 'envs'
    envs.mkdir()
    guide_name = 'CLAUDE.md' if agent == 'claude' else 'AGENTS.md'
    guide = _GUIDE.read_text(encoding='utf-8')
    (workspace / guide_name).write_text(guide, encoding='utf-8')
    remote = urlsplit(source).scheme in {'http', 'https'}
    child_env = authoring_env(agent, workspace)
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
            prompt += (
                ' To copy from the source host, use git clone -- URL or '
                'curl -fsSL --proto =http,https -- URL.'
            )
        argv = [
            str(Path(binary).absolute()),
            *sandbox_args(agent, source, mode, history, headless),
        ]
        if agent == 'claude':
            argv.extend(['--effort', 'max'])
        else:
            argv.extend(['-c', 'model_reasoning_effort="ultra"'])
        argv.extend(['--', prompt])
        started = datetime.now(timezone.utc)
        child_env['DEEPGYM_BUILD_CHANNEL'] = channel
        result = run_cli(argv, workspace, child_env, headless=headless)
    if headless:
        scrub = trace_scrubber(source, child_env)
        safe_prompt, safe_source, safe_workspace = scrub([prompt, source, str(workspace)])
        env = MultiTurnEnvironment(name='gym-builder', task=safe_prompt, files={guide_name: guide})
        initial = Observation(
            step=0,
            content=safe_prompt,
            metadata={'source': safe_source, 'workspace': safe_workspace},
        )
        try:
            _record(agent, env, initial, argv, result, started, datetime.now(timezone.utc), scrub)
        except (OSError, ValueError, sqlite3.Error) as exc:
            print(f'Authoring trace could not be recorded: {exc}', file=sys.stderr)
    if result.returncode:
        raise ValueError(f'{agent} exited with code {result.returncode}. QA did not run.')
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
    delivered = deliver(workspace, gym.name)
    print(f'Gym: {delivered}', flush=True)
    report = gate_build(delivered, mode, delivered.parent.parent / 'SOURCE.md')
    write_report(report)
    print(format_table([report]))
    return report
