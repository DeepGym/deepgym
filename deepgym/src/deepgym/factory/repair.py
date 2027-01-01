"""Let an agent repair the verifier of a gym that does not grade answers as a person settled them.

It is a build but for its beginning: the agent's workspace, lock, QA channel and record are those of
:mod:`deepgym.factory.builder`. The agent works on a copy, so whatever comes of it, the gym stays as
it is.
"""

from __future__ import annotations

import functools
import shutil
import sys
from collections.abc import Callable, Sequence
from contextlib import ExitStack, nullcontext
from dataclasses import replace
from pathlib import Path

from deepgym.case_text import some
from deepgym.exceptions import DeepGymError
from deepgym.factory.approval import snapshot
from deepgym.factory.build_record import BuildRecord
from deepgym.factory.builder_checks import Checks, Reporter
from deepgym.factory.builder_gate import GateNotRunError, qa_client, repository_data
from deepgym.factory.builder_preview import preview_channel, validate_preview_mode
from deepgym.factory.builder_prompt import repair_prompt
from deepgym.factory.builder_sandbox import AgentName, check_agent
from deepgym.factory.builder_start import (
    UNSAFE_LOCAL_QA,
    NotReadyError,
    check_ready,
    check_system,
    start_note,
    wait_for_enter,
)
from deepgym.factory.builder_steps import check_delivered, opened, run_agent
from deepgym.factory.builder_told import Told
from deepgym.factory.builder_workspace import check_out
from deepgym.factory.host_cli import host_cli
from deepgym.factory.node_check import check_node
from deepgym.factory.repair_gate import Before, gate_repair, look
from deepgym.factory.repair_work import Hole, lay_out
from deepgym.harbor.environment import HarborEnvironment
from deepgym.qa import QAReport
from deepgym.qa.answer_files import answer_suffix
from deepgym.qa.evidence import quoted
from deepgym.qa.marks import Marks
from deepgym.registry import load_environment_dir


def repair(
    gym: Path,
    answers: Sequence[Path],
    agent: AgentName,
    out: Path | None,
    *,
    headless: bool,
    mode: str,
    unsafe_local_qa: bool = False,
    bring: Callable[[Path, Marks], None] = lambda copy, before: None,
) -> BuildRecord:
    """Find what a person has settled and the verifier of *gym* grades otherwise, let *agent* repair
    a copy, and print where the repaired gym is and what QA says of it. *answers* are the folders of
    the answers that are kept for *gym*. Before the copy is checked, *bring* is called with it and
    with what the answers got before, so that they can be kept for the copy too, whatever comes of
    the check. Return the record of the build.

    Raises:
        ValueError: If *gym* takes no answers, or is a Harbor task.
        DeepGymError: If it does not load.
        NotReadyError: If there is nothing to repair, or what a build needs is missing here. Nothing
            was started.
        NoGymError: If the CLI failed or left a gym that the gate cannot take.
        GateNotRunError: If the QA backend stopped working.
        KeyboardInterrupt: If Ctrl-C stopped it.
    """
    gym = gym.resolve()
    _check_repairable(gym)
    check_system()
    check_agent(agent, headless)
    validate_preview_mode(mode, unsafe_local_qa)
    source = str(gym)
    cli = host_cli(agent, source)
    if out is not None:
        check_out(source, out)
    if limits := check_ready(agent, mode, None):
        raise NotReadyError(f'{limits} So repair it with --mode docker, e2b or modal')
    check_node(agent, cli[0])
    if mode == 'local':
        print(UNSAFE_LOCAL_QA, file=sys.stderr, flush=True)
    client = qa_client(mode)
    with ExitStack() as stack:
        try:
            was = stack.enter_context(snapshot(gym, 'a repair'))
        except (ValueError, DeepGymError) as exc:
            raise NotReadyError(str(exc)) from exc
        # A person's own history of the gym is no part of it, and the gate lets nobody make one.
        shutil.rmtree(was / '.git', ignore_errors=True)
        (was / '.git').unlink(missing_ok=True)
        if found := repository_data(was):
            named = some([str(path).removeprefix(f'{was}/') for path in found])
            raise NotReadyError(
                f'{gym.name} holds {named}, which Git could take for a part of a repository. No '
                'build delivers such a gym, so give that another name first'
            )
        print(
            f'QA runs on {gym.name} first, with the answers that are kept for it. If a settled one '
            'does not score as its person said, the agent then repairs a copy of the gym. Its '
            'model provider gets the gym for this, with its verifier.',
            flush=True,
        )
        try:
            before = look(was, answers, client)
        except GateNotRunError as exc:
            raise NotReadyError(f'QA of {gym.name} cannot run here: {exc}') from exc
        print(_found(before))
        print(start_note(agent, source, headless, '', repair=True), flush=True)
        if not headless:
            wait_for_enter()
        with opened(
            source,
            cli,
            out,
            agent=agent,
            headless=headless,
            mode=mode,
            unsafe_local_qa=unsafe_local_qa,
            repair=True,
        ) as new:
            lay_out(was, before.holes, before.listed, new.workspace)
            note = gym.parent.parent / 'SOURCE.md'
            if gym.parent.name == 'envs' and note.is_file():
                shutil.copyfile(note, new.workspace / note.name)  # It goes on with the new gym.
            gate = functools.partial(gate_repair, before, dg=client)
            checks = Checks(mode)

            def for_agent(made: Path, source_note: Path) -> QAReport:
                return gate(made, for_agent=True, runs=checks.asked)

            def check(made: Path, runs: Reporter) -> QAReport:
                bring(made, before.marks)
                return gate(made, runs=runs)

            said = run_agent(
                # It reads its workspace alone: the gym holds the answers that it does not get.
                replace(new, source=str(new.workspace)),
                lambda _: repair_prompt(new.log.record.guide, agent, gym.name, mode, headless),
                nullcontext(),
                preview_channel(
                    new.workspace,
                    mode,
                    unsafe_local_qa=unsafe_local_qa,
                    gate=Told(for_agent, mode) if headless else for_agent,
                ),
            )
            new.log.update(gym=gym.name)
            try:
                check_delivered(new, gym.name, check, checks)
            finally:  # Behind the long table, as it names what a person should look at.
                if said:
                    print(f'\nThe agent said last:\n\n{quoted(said)}')
    return new.log.record


def _check_repairable(gym: Path) -> None:
    """Raise a ValueError if *gym* takes no answers, or is a Harbor task."""
    env = load_environment_dir(gym)
    answer_suffix(env)
    if isinstance(env, HarborEnvironment):
        raise ValueError(
            f'{gym.name} is a Harbor task: it has no verifier.py that an agent could repair. So '
            'correct its tests yourself'
        )


def _found(before: Before) -> str:
    """Name each hole and what the agent gets of it, and what else is wrong with the gym."""
    lines = [f'- {hole.control.label}: the agent gets {_gets(hole)}' for hole in before.holes]
    several = f'{len(lines)} answers do not score as a person settled them:'
    found = several if len(lines) > 1 else '1 answer does not score as a person settled it:'
    lines += [
        f'deepgym check refuses {before.gym.name} as it is, and a repair leaves that so: '
        f'{check.details}'
        for check in before.refused
    ]
    return '\n'.join([found, *lines])


def _gets(hole: Hole) -> str:
    if not hole.held_back:
        return 'the answer itself'
    but = f'. Here that input shows nothing: {hole.no_proof}' if hole.no_proof else ''
    return f'its input, and not the answer{but}'
