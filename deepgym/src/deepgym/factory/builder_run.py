"""What one answer gets from the gym of a build, for the agent that asks with ``deepgym run``."""

from __future__ import annotations

import shlex
import time
from pathlib import Path

from deepgym.cli_next_steps import only_controls
from deepgym.exceptions import IncompatibleTaskError
from deepgym.factory.builder_gate import name_image, qa_client
from deepgym.models import REFERENCE_ACTIONS, MultiTurnEnvironment, RunResult
from deepgym.qa.evidence import SANDBOX_ERRORS, lost_run
from deepgym.qa.outage import QAClient
from deepgym.qa.patch_reference import stderr_without_receipts
from deepgym.registry import load_environment_dir


def run_answer(gym: Path, answer: str, mode: str, image: str | None = None) -> RunResult:
    """What *answer* gets from the *gym*, a copy of the builder's own, as ``deepgym run`` tells it.
    *image* is the one that the build names for its gym.

    Raises:
        IncompatibleTaskError: If the gym takes no single answer.
    """
    if image:
        name_image(gym.parent, image)
    gym, own = gym.resolve(), Path('envs', gym.name)
    try:
        env = load_environment_dir(gym)
    except ValueError as exc:  # It names the files of the copy, and the agent has its own.
        raise ValueError(str(exc).replace(str(gym), str(own))) from exc
    if isinstance(env, MultiTurnEnvironment):
        command = f'deepgym qa {shlex.quote(str(own))} --mode {mode}'
        how = only_controls(gym.name, own, command)
        if env.reference_actions is None:  # No control runs without it.
            how = f'First write {own / REFERENCE_ACTIONS}, the episode that must score 1.0. {how}'
        raise IncompatibleTaskError(how)
    client, began = QAClient(qa_client(mode)), time.perf_counter()
    try:
        result = client.run(env, answer)
    except Exception as exc:  # The agent has to see what broke, as far as QA tells it.
        lost = lost_run(exc)
        if client.stopped and lost.error_type in SANDBOX_ERRORS:
            raise  # The provider is down. That is not the gym's doing.
        took = (time.perf_counter() - began) * 1000
        return lost.model_copy(update={'execution_time_ms': took})
    return result.model_copy(update={'stderr': stderr_without_receipts(result)})
