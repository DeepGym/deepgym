"""What one answer gets from the gym of a build, for the agent that asks with ``deepgym run``."""

from __future__ import annotations

import shlex
import time
from pathlib import Path

from deepgym.cli_next_steps import only_controls
from deepgym.exceptions import IncompatibleTaskError, TimeoutError, VerifierError
from deepgym.factory.builder_gate import name_image, qa_client
from deepgym.models import REFERENCE_ACTIONS, MultiTurnEnvironment, RunResult
from deepgym.qa.patch_reference import stderr_without_receipts
from deepgym.registry import load_environment_dir
from deepgym.sandbox import error_result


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
    began = time.perf_counter()
    try:
        result = qa_client(mode).run(env, answer)
    except (VerifierError, TimeoutError) as exc:  # The agent has to see how its verifier broke.
        took = (time.perf_counter() - began) * 1000
        return error_result(exc).model_copy(update={'execution_time_ms': took})
    return result.model_copy(update={'stderr': stderr_without_receipts(result)})
