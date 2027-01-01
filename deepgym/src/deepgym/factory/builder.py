"""Launch a local authoring CLI and gate the single gym it leaves in the workspace."""

from __future__ import annotations

import ipaddress
import os
import re
import sys
from functools import partial
from pathlib import Path
from urllib.parse import urlsplit

from deepgym.factory.build_ending import qa_command, without_gym
from deepgym.factory.build_record import (
    AgentStoppedError,
    BuildRecord,
)
from deepgym.factory.builder_checks import Checks
from deepgym.factory.builder_codex import reads_only
from deepgym.factory.builder_gate import gate_build, name_image
from deepgym.factory.builder_git import head, repository, source_history
from deepgym.factory.builder_github import github_repository
from deepgym.factory.builder_preview import preview_channel, validate_preview_mode
from deepgym.factory.builder_prompt import launch_prompt
from deepgym.factory.builder_request import REQUEST_FILE, read_request
from deepgym.factory.builder_run import run_answer
from deepgym.factory.builder_sandbox import AgentName, check_agent, check_source
from deepgym.factory.builder_source import AgentRefusedError
from deepgym.factory.builder_start import (
    UNSAFE_LOCAL_QA,
    check_ready,
    check_system,
    start_note,
    wait_for_enter,
)
from deepgym.factory.builder_steps import Opened, check_delivered, opened, run_agent
from deepgym.factory.builder_told import Told
from deepgym.factory.builder_workspace import (
    SeveralGymsError,
    check_out,
    only_gym,
)
from deepgym.factory.host_cli import host_cli
from deepgym.factory.node_check import check_node
from deepgym.factory.open_points import open_points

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


def _reading_note(agent: AgentName, source: str) -> str:
    """What follows the reason why a build from *source* has no gym: what Codex's commands get from
    an address, and how to give the *agent* the rest. '' for any other build."""
    reads = reads_only(source) if agent == 'codex' else ''
    more = 'If the gym needs more, download the source yourself and give the build the folder.'
    return f' {reads} {more}' if reads else ''


def gym_image(image: str | None, mode: str) -> str | None:
    """The image that a build's gym runs in: *image*, or without one that of
    ``DEEPGYM_CONTAINER_IMAGE`` with a *mode* that reads it.

    Raises:
        AgentRefusedError: If *image* has no name, or *mode* takes none.
    """
    if image is None and mode in ('docker', 'apple'):
        return os.environ.get('DEEPGYM_CONTAINER_IMAGE') or None
    if image == '':  # An unset variable of the person's, say.
        raise AgentRefusedError('--image has no name')
    if image and mode == 'local':
        raise AgentRefusedError('--image needs a sandbox. --mode local runs a gym on this machine.')
    return image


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
    agent gets the words of *request*, or of the file it names. The gym runs in *image* (see
    :func:`gym_image`).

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
    check_system()
    image = gym_image(image, mode)
    check_agent(agent, headless)
    validate_preview_mode(mode, unsafe_local_qa)  # Before the workspace exists.
    source = _source(source)
    check_source(agent, source)
    binary, credential = host_cli(agent, source)
    if out is not None:
        check_out(source, out)
    asked = read_request(request) if request is not None else None
    limits = check_ready(agent, mode, image)
    check_node(agent, binary)
    if mode == 'local':
        print(UNSAFE_LOCAL_QA, file=sys.stderr, flush=True)
    if asked:
        print(asked.note())
    print(start_note(agent, source, headless, limits), flush=True)
    if not headless:
        wait_for_enter()
    with opened(
        source,
        (binary, credential),
        out,
        agent=agent,
        headless=headless,
        mode=mode,
        unsafe_local_qa=unsafe_local_qa,
        request_file=asked.file if asked else None,
        image=image,
        source_commit=head(repository(source)),
    ) as new:
        if asked:
            (new.workspace / REQUEST_FILE).write_bytes(asked.words.encode())
            # A copy outside the agent's workspace, to start this build again.
            kept = new.home.parent / REQUEST_FILE
            kept.write_bytes(asked.words.encode())
            new.log.update(request=str(kept))
        author_gym(new, limits)
    return new.log.record


def author_gym(build: Opened, limits: str) -> None:
    """Let the agent of *build* write its gym, or go on with it, and check that. *limits* is what
    :func:`~deepgym.factory.builder_start.check_ready` returned. :func:`build` says what is
    raised."""
    log, envs, source, asked = build.log, build.workspace / 'envs', build.source, build.log.record
    mode, image = asked.mode, asked.image
    repo = repository(source)
    fix = repo is not None or github_repository(source) is not None
    checks = Checks(mode)
    gate = partial(gate_build, mode=mode, fix=fix, repo=repo, image=image)
    for_agent = partial(gate, runs=checks.asked)
    last_words = run_agent(
        build,
        lambda history: launch_prompt(
            asked.guide,
            asked.agent,
            source,
            mode,
            history,
            asked.headless,
            limits,
            requested=bool(asked.request),
        ),
        source_history(repo, build.home.parent),
        preview_channel(
            build.workspace,
            mode,
            unsafe_local_qa=asked.unsafe_local_qa,
            gate=Told(for_agent, mode) if asked.headless else for_agent,
            run=partial(run_answer, mode=mode, image=image),
        ),
    )
    if image:
        name_image(envs, image)
    try:
        gym, aside = only_gym(envs, build.scrub)
    except SeveralGymsError as exc:
        chosen = qa_command(f'{envs}/NAME', mode)
        raise AgentStoppedError(str(exc), f'Next: choose one of them and run {chosen}') from exc
    except ValueError as exc:
        why = f'{exc}{_reading_note(asked.agent, source)}'
        raise AgentStoppedError(why, without_gym(log.record, last_words)) from exc
    for name, why in aside.items():
        print(f'Set aside: {name}: {why}')
    log.update(gym=gym.name)
    try:
        check_delivered(
            build,
            gym.name,
            lambda made, runs: gate(made, source_note=made.parent.parent / 'SOURCE.md', runs=runs),
            checks,
        )
    finally:  # Behind the long table, and also if the gate could not run.
        if delivered := log.record.gym_path:
            note = Path(delivered).parent.parent / 'SOURCE.md'
            print(f'\n{open_points(note, build.scrub, last_words)}')
