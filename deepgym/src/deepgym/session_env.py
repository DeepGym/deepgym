"""Run a function-style coding environment as a shell session.

A single-turn coding env grades one answer file: its verifier gets the file's path. As a
session the agent works in a shell, writes that file in its work directory and sends
``done``. The env's own verifier then grades the file there, the same code a single-turn run
uses, so imported benchmarks (MBPP, EvalPlus, BigCodeBench) work for multi-turn agents too.
"""

from __future__ import annotations

from deepgym.benchmark_envs import RepoPatchEnvironment
from deepgym.harbor import HarborEnvironment
from deepgym.models import Action, Environment, MultiTurnEnvironment, stated_difficulty
from deepgym.verifier_template import render_verifier, split_future_imports

SOLUTION_FILE = 'solution.py'
"""Where the agent writes its answer, relative to its work directory."""

_ANSWER_NOTE = (
    f'Write your answer to `{SOLUTION_FILE}` in your working directory, then send `done`.'
)

_PRELUDE = """\
import os as _dg_os
import sys as _dg_sys

_dg_sys.argv[1:] = [{entry!r}]
_dg_os.environ["DEEPGYM_CASE_TIMEOUT"] = {case_timeout!r}
"""
"""Hands the verifier the answer file as its first argument, as a single-turn run does, and
gives each solution call the env's own limit (a session sets no DEEPGYM_CASE_TIMEOUT)."""


def as_session_env(
    env: Environment | MultiTurnEnvironment | HarborEnvironment,
) -> MultiTurnEnvironment | HarborEnvironment:
    """Return *env* as an environment a session can run; a multi-turn or Harbor env as it is.

    A function-style coding env becomes a shell episode: an empty work directory, the task
    with a note on where the answer goes, and as final verifier the env's own verifier
    grading :data:`SOLUTION_FILE`. Its time limit bounds each command and the final
    verifier. Its reference answer, written there, is the reference episode. Every process
    the agent left running is killed before that verifier runs (``stop_agent_before_grading``),
    so none can change the files it reads or starve it.

    Raises:
        ValueError: If *env* has a setting a session can't carry over unchanged.
    """
    if isinstance(env, MultiTurnEnvironment | HarborEnvironment):
        return env
    if problem := _unsupported(env):
        raise ValueError(f'{env.name or "This env"} cannot run as a session: {problem}')
    future, rest = split_future_imports(render_verifier(env.verifier_source, env.verifier_mode))
    prelude = _PRELUDE.format(entry=SOLUTION_FILE, case_timeout=str(env.case_timeout))
    reference = env.reference_solution
    return MultiTurnEnvironment(
        name=env.name,
        task=f'{env.task.rstrip()}\n\n{_ANSWER_NOTE}\n',
        final_verifier_code=f'{future}{prelude}{rest}',
        stop_agent_before_grading=True,
        timeout_per_step=env.timeout,
        image=env.image,
        snapshot=env.snapshot,
        **stated_difficulty(env),
        domain=env.domain,
        tags=env.tags,
        reference_actions=None
        if reference is None
        else [
            Action(action_type='write_file', path=SOLUTION_FILE, content=reference),
            Action(action_type='done'),
        ],
    )


def _unsupported(env: Environment) -> str | None:
    """Why *env* can't run as a session as it is, or None."""
    if isinstance(env, RepoPatchEnvironment):
        return 'its verifier grades a patch to a repository, not an answer file'
    if env.type != 'coding':
        return f'it is a {env.type} env, not a coding one'
    if env.language != 'python':
        return f'its answers are {env.language}, and the session answer file is Python'
    if env.test_cases is not None:
        return 'its test cases are a file beside the verifier'
    if env.env_vars:
        return 'it sets environment variables for the run'
    if env.support_files:
        # A session verifier runs in the agent's folder, where they could be rewritten.
        return 'its support files are modules beside the verifier'
    return None
