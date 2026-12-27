"""Launch a local authoring CLI and gate the single gym it leaves in the workspace."""

from __future__ import annotations

import ipaddress
import os
import re
import shutil
import signal
import sys
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

from deepgym.agents.versions import SUPPORTED_CLIS
from deepgym.factory.build_ending import ending, qa_command, without_gym
from deepgym.factory.build_record import (
    EXIT_INTERRUPTED,
    AgentStoppedError,
    BuildRecord,
    NoGymError,
)
from deepgym.factory.build_store import (
    BuildLog,
    builds_dir,
    new_build_id,
    remove_left_folders,
)
from deepgym.factory.builder_credentials import (
    authoring_env,
    host_credential,
    remove_left_logins,
    signed_in,
    trace_scrubber,
)
from deepgym.factory.builder_gate import GateNotRunError, deliver, gate_build
from deepgym.factory.builder_git import HISTORY, HISTORY_ENV, repository, source_history
from deepgym.factory.builder_github import github_repository
from deepgym.factory.builder_path import cli_program
from deepgym.factory.builder_preview import preview_channel, validate_preview_mode
from deepgym.factory.builder_process import run_cli
from deepgym.factory.builder_prompt import launch_prompt
from deepgym.factory.builder_reads import (
    mounted,
    python_folders,
    readable_paths,
    unreadable_paths,
)
from deepgym.factory.builder_request import REQUEST_FILE, read_request
from deepgym.factory.builder_sandbox import AgentName, check_agent, check_source, sandbox_args
from deepgym.factory.builder_session import Session
from deepgym.factory.builder_source import AgentRefusedError
from deepgym.factory.builder_start import (
    UNSAFE_LOCAL_QA,
    NotReadyError,
    check_claude,
    check_cli,
    check_ready,
    start_note,
    wait_for_enter,
)
from deepgym.factory.builder_temp import claude_temp
from deepgym.factory.builder_workspace import (
    SeveralGymsError,
    check_out,
    new_workspace,
    only_gym,
)
from deepgym.qa import format_table, write_report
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
    request: str | None = None,
    image: str | None = None,
) -> BuildRecord:
    """Create a fresh workspace, run the selected CLI and print the gym path and QA verdict. The
    agent gets the words of *request*, or of the file it names. The gym runs in *image*, by default
    in the one of ``DEEPGYM_CONTAINER_IMAGE`` with a *mode* that reads it.

    The build keeps a record of itself as it runs, for the DeepGym UI to show, and returns it
    once the gate has reported.

    Raises:
        RequestError: If *request* holds no words.
        NotReadyError: If the gate or the CLI's sandbox cannot run here, or the CLI is missing,
            signed out or too old. Nothing was started.
        NoGymError: If the CLI failed or left a gym that the gate cannot take. An
            AgentStoppedError if the session ended without an error and without one gym.
        GateNotRunError: If the QA backend stopped working after the session.
        KeyboardInterrupt: If Ctrl-C stopped the build, before the CLI started or while it ran.
    """
    if image is None and mode in ('docker', 'apple'):
        image = os.environ.get('DEEPGYM_CONTAINER_IMAGE') or None
    elif image == '':  # An unset variable of the person's, say.
        raise AgentRefusedError('--image has no name')
    elif image and mode == 'local':
        raise AgentRefusedError('--image needs a sandbox. --mode local runs a gym on this machine.')
    check_agent(agent, headless)
    validate_preview_mode(mode, unsafe_local_qa)  # Before the workspace exists.
    source = _source(source)
    check_source(agent, source)
    executable = SUPPORTED_CLIS['anthropic' if agent == 'claude' else 'openai'].command
    found = shutil.which(executable)
    if not found:
        raise NotReadyError(f'{executable} is not on PATH. Install and sign in to the CLI first.')
    binary = cli_program(executable, found)
    try:
        credential = host_credential(agent)
    except ValueError as exc:
        raise NotReadyError(str(exc)) from exc
    version = check_cli(agent, binary, source)
    if agent == 'claude':
        check_claude(version)
    if out is not None:
        check_out(source, out)
    asked = read_request(request) if request is not None else None
    limits = check_ready(agent, mode, image)
    if mode == 'local':
        print(UNSAFE_LOCAL_QA, file=sys.stderr, flush=True)
    if asked:
        print(asked.note())
    print(start_note(agent, source, headless, limits), flush=True)
    if not headless:
        wait_for_enter()
    remove_left_logins()
    remove_left_folders(builds_dir(), f'{HISTORY}*')
    build_id = new_build_id()
    workspace = new_workspace(source, out)
    print(f'Workspace: {workspace}', flush=True)
    envs = workspace / 'envs'
    envs.mkdir()
    guide_name = 'CLAUDE.md' if agent == 'claude' else 'AGENTS.md'
    guide = _GUIDE.read_text(encoding='utf-8')
    (workspace / guide_name).write_text(guide, encoding='utf-8')
    if asked:
        (workspace / REQUEST_FILE).write_bytes(asked.words.encode())
    repo = repository(source)
    fix = repo is not None or github_repository(source) is not None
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
        request_file=asked.file if asked else None,
        image=image,
        guide=guide_name,
        workspace=str(workspace),
        started_at=datetime.now(timezone.utc),
    )
    with BuildLog.start(record, scrub) as log:
        home = log.agent_home()
        if asked:  # A copy outside the agent's workspace, to start this build again.
            kept = home.parent / REQUEST_FILE
            kept.write_bytes(asked.words.encode())
            log.update(request=str(kept))
        child_env = authoring_env(agent, workspace, home, credential.env, binary)
        session = Session(log, scrub) if headless else None
        # The history copy lives only while the CLI runs. The sandboxed CLI cannot reach a QA
        # backend, so in both modes its QA requests go to this process through the channel.
        with (
            source_history(repo, home.parent) as history,
            preview_channel(
                workspace, mode, unsafe_local_qa=unsafe_local_qa, fix=fix, repo=repo, image=image
            ) as channel,
            claude_temp() if agent == 'claude' else nullcontext() as temp,
        ):
            prompt = launch_prompt(
                guide_name, agent, source, mode, history, headless, limits, requested=bool(asked)
            )
            readable = readable_paths(workspace, home, source, history, binary, child_env)
            if agent == 'codex':  # Claude Code follows a link's own entry, Codex does not.
                readable += python_folders()
            else:
                readable = (*mounted(readable), temp)
                child_env['CLAUDE_CODE_TMPDIR'] = str(temp)
            closed = unreadable_paths(home, binary)
            argv = [
                binary,
                *sandbox_args(
                    agent,
                    source,
                    mode,
                    history,
                    headless,
                    home,
                    readable,
                    closed,
                    workspace=workspace,
                ),
            ]
            if agent == 'claude':
                argv.extend(['--effort', 'max'])
            else:
                argv.extend(['-c', 'model_reasoning_effort="ultra"'])
            argv.extend(['--', prompt])
            started = datetime.now(timezone.utc)
            child_env['DEEPGYM_BUILD_CHANNEL'] = channel
            if history:
                child_env[HISTORY_ENV] = str(history)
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
            exited = f'{agent} exited with code {result.returncode}. QA did not run.'
            said = f'It said: {session.error.rstrip(".")}.' if session and session.error else ''
            why = ' '.join(filter(None, (exited, said, credential.renew)))
            raise NoGymError(why, ending(log.record))
        try:
            gym, aside = only_gym(envs)
        except SeveralGymsError as exc:
            chosen = qa_command(f'{envs}/NAME', mode)
            raise AgentStoppedError(str(exc), f'Next: choose one of them and run {chosen}') from exc
        except ValueError as exc:
            last_words = session.last_words if session else ''
            raise AgentStoppedError(str(exc), without_gym(log.record, last_words)) from exc
        for name, why in aside.items():
            print(f'Set aside: {name}: {why}')
        log.update(gym=gym.name)
        try:
            delivered = deliver(workspace, gym.name)
            print(f'Gym: {delivered}', flush=True)
            log.update(gym_path=str(delivered))
            note = delivered.parent.parent / 'SOURCE.md'
            report = gate_build(delivered, mode, note, fix=fix, repo=repo, image=image)
        except GateNotRunError as exc:
            exc.following = ending(log.record)
            raise
        except ValueError as exc:  # It holds what no gym may, such as a link or an approval.
            again = qa_command(log.record.gym_path or str(gym), mode)
            raise NoGymError(str(exc), f'Next: correct the gym, then run {again}') from exc
        # Recorded first, so an error saving the report leaves the gate's own status.
        log.gated(report, _environment_hash(delivered))
        # Saved as `deepgym qa FOLDER` saves a folder's report: by the folder that was tested.
        write_report(report.model_copy(update={'folder': str(delivered.resolve())}))
        print(format_table([report]))
    return log.record
