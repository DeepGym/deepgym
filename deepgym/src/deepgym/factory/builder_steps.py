"""The steps that every build takes, whether its agent writes a gym or repairs one: open the
workspace, run the agent's CLI in it, and check the gym that it leaves."""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from shutil import rmtree
from subprocess import CompletedProcess

from pydantic import JsonValue

from deepgym.cli_codex_login import codex_metrics_off
from deepgym.cli_interrupt import caused
from deepgym.factory.build_again import moved_from, session_id
from deepgym.factory.build_ending import after_a_stop, ending, qa_command, unchecked
from deepgym.factory.build_record import BadGymError, BuildRecord, NoGymError
from deepgym.factory.build_store import (
    BuildLog,
    agent_home,
    builds_dir,
    new_build_id,
    remove_left_folders,
)
from deepgym.factory.builder_checks import Checks, Reporter
from deepgym.factory.builder_credentials import (
    HostCredential,
    authoring_env,
    remove_left_logins,
    signed_in,
    trace_scrubber,
)
from deepgym.factory.builder_gate import GateNotRunError, deliver
from deepgym.factory.builder_git import HISTORY, HISTORY_ENV
from deepgym.factory.builder_path import programs
from deepgym.factory.builder_preview import PREVIEW_DIR
from deepgym.factory.builder_process import run_cli
from deepgym.factory.builder_prompt import resume_prompt
from deepgym.factory.builder_reads import (
    mounted,
    python_folders,
    readable_paths,
    unreadable_paths,
)
from deepgym.factory.builder_renewal import go_on, run_through_renewals
from deepgym.factory.builder_sandbox import AgentName, sandbox_args
from deepgym.factory.builder_session import Session
from deepgym.factory.builder_temp import claude_temp
from deepgym.factory.builder_workspace import new_workspace
from deepgym.factory.builds_apart import other_builds
from deepgym.process_groups import INTERRUPTED_EXITS
from deepgym.qa import QACheck, QAReport, format_table, write_report
from deepgym.qa.report import CONTROLS_CHECK
from deepgym.redaction import Scrub
from deepgym.registry import load_environment_dir
from deepgym.traces.schema import environment_sha256

_GUIDE = Path(__file__).with_name('authoring.md')
_STOPPED = 'The build was stopped, and it goes on from here.'


@dataclass(frozen=True)
class Opened:
    """A build that has its workspace and keeps its record."""

    log: BuildLog
    source: str
    """What its agent works from, whole: the record holds it redacted."""
    guide: str
    """What the file at the top of its workspace says."""
    home: Path
    """The home of its CLI."""
    cli: tuple[str, HostCredential]
    """The CLI's program and what it signs in with."""
    secrets: set[str]
    """What nobody may read in what is kept of the session, the login first."""
    scrub: Scrub
    """Takes the *secrets* of the moment out of it."""
    earlier: Sequence[dict[str, JsonValue]] = ()
    """What its CLI printed before the build ended without a gym, if it goes on now."""

    @property
    def workspace(self) -> Path:
        """The folder that its agent works in."""
        return Path(self.log.record.workspace)


@contextmanager
def _says_how_to_go_on(log: BuildLog) -> Iterator[None]:
    """Say how to go on later with the build of *log* if it is stopped in the block."""
    try:
        yield
    except BaseException as exc:
        if caused(exc) and (how := after_a_stop(log.record)):
            print(how, file=sys.stderr)
        raise


@contextmanager
def opened(
    source: str,
    cli: tuple[str, HostCredential],
    out: Path | None,
    *,
    agent: AgentName,
    **asked: str | bool | None,
) -> Iterator[Opened]:
    """Make the workspace of a new build from *source*, at *out* if it names a folder, with the
    guide for its *agent*, an empty ``envs/`` and, if it gets Node, an empty ``package.json``. Keep
    the build's record while it is open: *asked* are the fields of
    :class:`~deepgym.factory.build_record.BuildRecord` that say what was asked."""
    remove_left_logins()
    remove_left_folders(builds_dir(), f'{HISTORY}*')
    build_id = new_build_id()
    workspace = new_workspace(source, out)
    print(f'Workspace: {workspace}', flush=True)
    (workspace / 'envs').mkdir()
    name = 'CLAUDE.md' if agent == 'claude' else 'AGENTS.md'
    guide = _GUIDE.read_text(encoding='utf-8')
    (workspace / name).write_text(guide, encoding='utf-8')
    if 'node' in programs(cli[0]):
        # Else Node looks for one in the folders above, and one that a build may not read ends it
        # on macOS (24.24.0 and 26.15.1, not 22.24.0).
        (workspace / 'package.json').write_text('{}\n', encoding='utf-8')
    secrets = set(cli[1].secrets)
    scrub = trace_scrubber(source, secrets)
    shown = scrub([source])[0]
    record = BuildRecord(
        id=build_id,
        source=shown,
        source_redacted=shown != source,
        agent=agent,
        guide=name,
        workspace=str(workspace),
        started_at=datetime.now(timezone.utc),
        **asked,
    )
    with BuildLog.start(record, scrub) as log, _says_how_to_go_on(log):
        yield Opened(log, source, guide, log.agent_home(), cli, secrets, scrub)


@contextmanager
def reopened(record: BuildRecord, cli: tuple[str, HostCredential]) -> Iterator[Opened]:
    """Open the build *record* again, which has ended: as :func:`opened` yields a new one, with the
    workspace and the home of its CLI as they were left. An ``envs/`` that is gone is made anew."""
    remove_left_logins()
    remove_left_folders(builds_dir(), f'{HISTORY}*')
    # Not read from the workspace, where the agent may have put a link in its place.
    guide = _GUIDE.read_text(encoding='utf-8')
    secrets = set(cli[1].secrets)
    scrub = trace_scrubber(record.source, secrets)
    with BuildLog.start(record.goes_on(), scrub, again=True) as log, _says_how_to_go_on(log):
        rmtree(Path(record.workspace, PREVIEW_DIR), ignore_errors=True)  # Each run makes its own.
        Path(record.workspace, 'envs').mkdir(exist_ok=True)
        home = agent_home(builds_dir(), record.id)
        yield Opened(log, record.source, guide, home, cli, secrets, scrub, log.earlier())


def run_agent(
    build: Opened,
    prompt: Callable[[Path | None], str],
    history: AbstractContextManager[Path | None],
    channel: AbstractContextManager[str],
) -> str:
    """Run the CLI of *build* in its workspace until it ends, in its session if it goes on. Return
    what the agent said last, '' for one in a terminal.

    Args:
        build: The build. Its record says which agent runs, and how.
        prompt: The first message, for a *history* of the source that lies there.
        history: The copy of the source's history, if it has one.
        channel: Takes the ``deepgym qa`` of the session. Both live only while the CLI runs: the
            sandboxed CLI cannot reach a QA backend, so its QA requests go to this process.

    Raises:
        NoGymError: If the CLI failed.
        KeyboardInterrupt: If Ctrl-C stopped it.
    """
    log, home, workspace, (binary, credential) = build.log, build.home, build.workspace, build.cli
    agent, headless = log.record.agent, log.record.headless
    child_env = authoring_env(agent, workspace, home, credential.env, binary)
    session = Session(log, build.scrub, build.earlier) if headless else None
    with (
        history as past,
        channel as place,
        claude_temp() if agent == 'claude' else nullcontext() as temp,
    ):
        words = prompt(past)
        readable = readable_paths(workspace, home, build.source, past, binary, child_env)
        if agent == 'codex':  # Claude Code follows a link's own entry, Codex does not.
            readable += python_folders()
        else:
            readable = (*mounted(readable), temp)
            child_env['CLAUDE_CODE_TMPDIR'] = str(temp)
        argv = [
            binary,
            *sandbox_args(
                agent,
                build.source,
                log.record.mode,
                headless,
                home,
                readable,
                (*unreadable_paths(home, binary), *other_builds(home, readable)),
                workspace=workspace,
            ),
        ]
        if agent == 'claude':
            argv.extend(['--effort', 'max'])
        else:
            argv.extend(['-c', 'model_reasoning_effort="ultra"', *codex_metrics_off()])
        child_env['DEEPGYM_BUILD_CHANNEL'] = place
        if past:
            child_env[HISTORY_ENV] = str(past)

        def run(said: str, *options: str) -> CompletedProcess[str]:
            # A login file is written last, and kept only while the CLI runs.
            return run_cli(
                [*argv, *options, '--', said],
                workspace,
                child_env,
                headless=headless,
                on_line=session.line if session else None,
                while_running=signed_in(home, credential),
            )

        started = datetime.now(timezone.utc)
        start = partial(run, words)
        if session and build.earlier:
            begun = session_id(build.earlier)
            told = resume_prompt(past, moved_from(log.record))
            start = partial(go_on, run, begun, told, _STOPPED, session.line)
        if session and credential.renew:
            result = run_through_renewals(start, run, child_env, build.secrets, session.line)
        else:
            result = start()
    if session:
        session.store(result, started, words, build.source, build.guide)
    if result.returncode in INTERRUPTED_EXITS:
        # Ctrl-C in an interactive build reaches only the CLI, which has the terminal,
        # so its ending on an interrupt is the build being stopped.
        raise KeyboardInterrupt
    if result.returncode:
        exited = f'{agent} exited with code {result.returncode}. QA did not run.'
        said = f'It said: {session.error.rstrip(".")}.' if session and session.error else ''
        kept = f'What it wrote is in {workspace}.' if credential.renew else ''
        why = ' '.join(filter(None, (exited, said, credential.renew, kept)))
        raise NoGymError(why, ending(log.record))
    return session.last_words if session else ''


def check_delivered(
    build: Opened, name: str, gate: Callable[[Path, Reporter], QAReport], checks: Checks
) -> QAReport:
    """Copy the gym *name* out of the workspace of *build*, let *gate* check the copy, and record,
    save and print its report. The build ends with it. *checks* are those of its session.

    Raises:
        BadGymError: If the gym holds what no gym may, such as a link or an approval, or stops the
            gate in another way.
        GateNotRunError: If the QA backend stopped working.
    """
    log = build.log
    try:
        delivered = deliver(build.workspace, name)
        print(f'Gym: {delivered}', flush=True)
        log.update(gym_path=str(delivered))
        again = qa_command(str(delivered), log.record.mode)
        report = gate(delivered, partial(checks.last, again))
    except GateNotRunError as exc:
        exc.following = ending(log.record)
        raise
    except Exception as exc:
        gym = log.record.gym_path or str(build.workspace / 'envs' / name)
        raise BadGymError(str(exc), unchecked(log.record, gym)) from exc
    # Recorded first, so an error saving the report leaves the gate's own status.
    log.gated(report, _environment_hash(delivered))
    # Saved as `deepgym qa FOLDER` saves a folder's report: by the folder that was tested.
    write_report(report.model_copy(update={'folder': str(delivered.resolve())}))
    shown = report.checks if log.record.repair else [*map(_unspoilt, report.checks)]
    print(format_table([report.model_copy(update={'checks': shown})]))
    return report


def _unspoilt(check: QACheck) -> QACheck:
    """*check* as a first build prints it. Its person is to write answers of their own next, before
    they know the grader, so of the agent's own answers it says how many held, and not what they
    are. After a repair they know both, and look for the answers that they settled."""
    if check.name != CONTROLS_CHECK or not check.passed:
        return check
    held, as_stated, _ = check.details.partition('every run as stated')
    return check.model_copy(update={'details': held + as_stated})


def _environment_hash(gym: Path) -> str | None:
    """Return the hash a run or a trace of the gym at *gym* carries, or None if it cannot load."""
    try:
        return environment_sha256(load_environment_dir(gym))
    except (OSError, ValueError):
        return None
