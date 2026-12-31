"""``deepgym build --repair GYM``: let an agent repair a verifier that does not grade answers as a
person settled them."""

from __future__ import annotations

import argparse
import contextlib
from pathlib import Path

from deepgym import cli_answers, cli_marks
from deepgym.factory.build_record import BuildRecord
from deepgym.factory.builder_source import AgentRefusedError
from deepgym.factory.repair import repair
from deepgym.qa.marks import Marks
from deepgym.registry import environment_dir


def run(args: argparse.Namespace) -> BuildRecord:
    """Repair a copy of the gym that *args* names, and keep its answers for that copy too, so that
    each later QA of it grades them.

    Raises:
        AgentRefusedError: If *args* name no gym, or what a repair does not take.
    """
    gym: Path = args.repair
    if args.source or args.request or args.image is not None:
        raise AgentRefusedError(
            '--repair takes the folder of a gym, and no source, --request or --image: the gym has '
            'its task and its image'
        )
    if not gym.is_dir():
        with contextlib.suppress(ValueError):  # The name of a registered one, as qa takes it.
            gym = environment_dir(str(gym)) or gym
    if not gym.is_dir():
        raise AgentRefusedError(f'{gym} is no folder. --repair takes the folder of a gym')
    # What it holds is noted there, also without any answers. So it stays a gym of its own when a
    # person puts the repaired copy in its place.
    cli_answers.answers_place(gym).mkdir(parents=True, exist_ok=True)
    kept = cli_answers.kept(gym)
    for line in kept.said:
        print(line)

    def bring(copy: Path, before: Marks) -> None:
        cli_answers.bring(kept.folders, copy)
        cli_marks.hold(copy, before)

    record = repair(
        gym,
        kept.folders,
        args.agent,
        args.out,
        headless=args.headless,
        mode=args.mode or 'docker',
        unsafe_local_qa=args.unsafe_local_qa,
        bring=bring,
    )
    if record.gym_path and record.report and record.report.passed:
        cli_marks.hold(Path(record.gym_path), None)  # The table has just said what the repair did.
    return record
