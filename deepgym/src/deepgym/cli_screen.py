"""Command line entry point for screening a task set with one or two models."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Collection, Iterator, Sequence
from contextlib import ExitStack, contextmanager, suppress
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, TextIO

from deepgym.cli_compare import how_to_compare
from deepgym.cli_running import tell
from deepgym.cli_settle import how_to_settle
from deepgym.sandboxes import PROVIDERS
from deepgym.screen_table import (
    attempt_line,
    cost_lines,
    cut_off_line,
    difficulty_line,
    ended_early_lines,
    no_verdict_lines,
    same_check_lines,
    start_line,
    task_line,
)

if TYPE_CHECKING:
    from deepgym.agents import TokenPrices
    from deepgym.screen import ScreenAttempt, Task

DEFAULT_CONCURRENCY = 10
"""Attempts running at once unless the caller says otherwise, as ``run-batch`` starts with.
A provider answers a wider burst on one key with rate-limit errors."""


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        'tasks',
        nargs='*',
        help='Registered task names, local task folders, or FILE.py:NAME for an environment '
        "a Python file defines (the file's code runs)",
    )
    parser.add_argument('--suite', help='Registered suite or family')
    parser.add_argument('--harbor', help='Harbor dataset directory or source')
    parser.add_argument(
        '--agent',
        default='openai-completion',
        help='What calls the model: openai-completion (default), anthropic-completion or '
        'claude-code for a single answer, openai-tool, anthropic-tool, codex or claude-code for '
        'a session, openai-computer or anthropic-computer for a desktop',
    )
    parser.add_argument('--model', required=True, help='Model ID, preferably a pinned revision')
    levels = ('low', 'medium', 'high', 'xhigh', 'max')
    parser.add_argument('--effort', choices=levels, help='How hard it thinks (default: the most)')
    parser.add_argument(
        '--mode',
        '--provider',
        choices=('local', 'daytona', *PROVIDERS),
        help='Where a session runs and answers are graded (required)',
    )
    parser.add_argument(
        '--attempts', type=int, help='Attempts per model and task (8, or 3 with --gate)'
    )
    parser.add_argument(
        '--min-valid', type=int, help='Verdicts needed for a band (default: min(6, attempts))'
    )
    parser.add_argument(
        '--gate', action='store_true', help='Stop on an unknown or a reward of at least 0.90'
    )
    parser.add_argument(
        '--second-model', help='Second model to probe after a first gate result below 0.90'
    )
    parser.add_argument(
        '--second-agent', help='Harness for the second model (default: same as first)'
    )
    parser.add_argument('--out', type=Path, default=Path('screen.jsonl'), help='New JSONL report')
    parser.add_argument(
        '--keep', type=Path, help='New text file listing tasks with mixed primary rewards'
    )
    parser.add_argument(
        '--allow-local-exec', action='store_true', help='Allow local model-generated code'
    )
    parser.add_argument(
        '--allow-model-credentials',
        action='store_true',
        help='Run the CLI agent in the sandbox of a session, where it can read its model provider '
        'credential. Without this and --host-relay, claude-code works there from this machine',
    )
    parser.add_argument(
        '--host-relay',
        action='store_true',
        help='Run the CLI agent in the sandbox of a session, and keep its model credential on the '
        "host, which forwards its calls with its own key or login, as the host's CLI finds them",
    )
    parser.add_argument(
        '--concurrency',
        type=int,
        default=DEFAULT_CONCURRENCY,
        help=f'Attempts running at once (default: {DEFAULT_CONCURRENCY})',
    )
    parser.add_argument(
        '--prices', type=Path, help='JSON file of list prices by model ID, to cost each attempt'
    )
    parser.add_argument(
        '--max-spend',
        type=float,
        metavar='USD',
        help='Start no further attempt once the attempts have cost this much (default: no limit)',
    )
    parser.add_argument(
        '--skip-start-state',
        action='store_true',
        help="Start the attempts without first grading each task's untouched start state",
    )


def _list_prices(path: Path, models: Collection[str]) -> dict[str, TokenPrices]:
    """Read the list prices of the screened *models* from the caller's JSON file."""
    from pydantic import TypeAdapter

    from deepgym.agents import TokenPrices

    listed = TypeAdapter(dict[str, TokenPrices]).validate_json(path.read_bytes())
    if missing := [model for model in models if model not in listed]:
        raise ValueError(f'{path} lists no prices for {", ".join(missing)}')
    return {model: listed[model] for model in models}


@contextmanager
def _created(path: Path, rows: Sequence[dict]) -> Iterator[TextIO]:
    """Create a file for what a screen finds. If the screen ends early, by Ctrl-C for one, and has
    no attempt in its *rows* yet, the file goes: it holds no result, and the same command has to be
    able to create it. What another screen has created under that name meanwhile stays."""
    with path.open('x', encoding='utf-8') as file:
        try:
            yield file
        except BaseException:
            with suppress(OSError):  # It may be gone, or its folder lets nothing go.
                # Not asked at the start: on a FAT drive a file gets its number with its first line.
                ours = os.path.samestat(os.fstat(file.fileno()), path.lstat())
                if ours and not any(row['attempts'] for row in rows):
                    path.unlink()
            raise


def run(args: argparse.Namespace) -> None:
    from deepgym import DeepGym, __version__
    from deepgym.computer_use import desktop_requirement
    from deepgym.console.job_agents import AGENTS, check_harbor_job
    from deepgym.console.schemas import CLI_AGENTS
    from deepgym.core import harbor_strict
    from deepgym.harbor import HarborEnvironment
    from deepgym.harbor.settings import TaskSettings
    from deepgym.models import MultiTurnEnvironment
    from deepgym.process_groups import runs_here
    from deepgym.sandboxes.protocol import LIFETIMES_S
    from deepgym.screen import policy_outcomes, validate_screen_config
    from deepgym.screen_batch import Spend, screen_batch
    from deepgym.screen_effort import check_effort
    from deepgym.screen_ready import check_fit, check_machine, check_options
    from deepgym.screen_runner import make_runner
    from deepgym.screen_start import grade_start_state
    from deepgym.screen_tasks import resolve_screen_tasks
    from deepgym.traces.checkout import deepgym_checkout
    from deepgym.traces.schema import environment_sha256

    attempts = args.attempts if args.attempts is not None else (3 if args.gate else 8)
    config = dict(
        model=args.model,
        attempts=attempts,
        min_valid=args.min_valid,
        gate=args.gate,
        second_model=args.second_model,
    )
    config['min_valid'] = validate_screen_config(**config)
    if args.second_agent and not args.second_model:
        raise ValueError('--second-agent requires --second-model')
    models = {args.model: args.agent}
    if args.second_model:
        models[args.second_model] = args.second_agent or args.agent
    for kind in models.values():
        if kind not in AGENTS:
            raise ValueError(f'Unknown agent {kind!r}; choose from {", ".join(AGENTS)}')
    if args.concurrency < 1:
        raise ValueError(f'--concurrency must be at least 1, got {args.concurrency}')
    if args.max_spend is not None and args.prices is None:
        raise ValueError('--max-spend needs --prices: without list prices no cost is known')
    prices = _list_prices(args.prices, models) if args.prices else None
    priced = prices is not None
    spend = Spend(args.max_spend)
    tasks = resolve_screen_tasks(args.tasks, suite=args.suite, harbor=args.harbor)
    check_fit(args, tasks, models)
    check_options(args, tasks, models)
    for kind in models.values():
        check_harbor_job(
            tasks.values(),
            kind,
            args.mode,
            strict=harbor_strict(),
            allow_model_credentials=args.allow_model_credentials,
        )
    for task_id, env in tasks.items():
        if isinstance(env, MultiTurnEnvironment) and (flags := desktop_requirement(env, args.mode)):
            raise ValueError(f'{task_id}: desktop sessions require {flags}')
        if isinstance(env, HarborEnvironment):
            if args.mode == 'local' or (
                not env.image and args.mode not in ('apple', 'docker', 'e2b')
            ):
                raise ValueError(f'{task_id}: Harbor needs a sandbox image this provider can boot')
    check_machine(args, tasks, models)  # after the tasks: a task's Python file may load the key
    check_effort(args, tasks, models)
    outputs = [args.out] if args.keep is None else [args.out, args.keep]
    if len({path.resolve() for path in outputs}) != len(outputs):
        raise ValueError('--out and --keep must name different files')
    for option, path in zip(('--out', '--keep'), outputs):
        if path.exists():
            raise FileExistsError(f'Output already exists: {path}. Name another file with {option}')
        path.parent.mkdir(parents=True, exist_ok=True)
    dg = DeepGym(mode=args.mode)
    runners = {
        model: make_runner(
            dg,
            kind,
            allow_model_credentials=kind in CLI_AGENTS and args.allow_model_credentials,
            host_relay=kind in CLI_AGENTS and args.host_relay,
            prices=prices[model] if prices else None,
            effort=args.effort,
        )
        for model, kind in models.items()
    }
    revision, dirty = deepgym_checkout()
    manifest = {name: environment_sha256(env) for name, env in tasks.items()}
    harbor = {
        name: TaskSettings.from_task(env.harbor_task)
        for name, env in tasks.items()
        if isinstance(env, HarborEnvironment)
    }
    header = {
        'type': 'header',
        'schema_version': 4,
        'protocol': 'rule17-screen' if args.gate else 'reward-spread',
        'models': models,
        'primary_model': args.model,
        'provider': dg.backend,
        'attempts_per_model': attempts,
        'min_valid': config['min_valid'],
        'sampling': {'effort': args.effort or 'maximum', 'output': 'provider maximum'},
        'concurrency': args.concurrency,
        'max_spend_usd': args.max_spend,
        'prices': {model: rates.model_dump() for model, rates in prices.items()}
        if prices
        else None,
        'deepgym_version': __version__,
        'deepgym_commit': revision,
        'dirty_checkout': dirty,
        'sandbox_lifetime_s': LIFETIMES_S.get(dg.backend),
        'harbor_settings': {name: settings.model_dump() for name, settings in harbor.items()},
        'tasks': manifest,
    }
    rows: list[dict] = []
    with ExitStack() as stack:
        report = stack.enter_context(_created(args.out, rows))
        keep = stack.enter_context(_created(args.keep, rows)) if args.keep else None

        def record(row: dict) -> None:
            # Flush each finished task so an interrupted screen retains its finished rows. A report
            # with one of them stays, so it is noted first: Ctrl-C can come right after its line.
            rows.append(row)
            print(json.dumps({'type': 'task', **row}, allow_nan=False), file=report, flush=True)
            if keep is not None and row['band'] == 'learnable':
                print(row['task_id'], file=keep, flush=True)
            print(task_line(row, priced=priced))

        def run_attempt(task: Task, model: str, number: int) -> ScreenAttempt:
            began = time.monotonic()
            attempt = runners[model](task, model, number)
            # Of several tasks each gets a line of its own. What Ctrl-C has ended is no news.
            if len(tasks) == 1 and not runs_here.get().cut_off:
                tell(attempt_line(attempt, model, number, attempts, time.monotonic() - began))
            return attempt

        print(json.dumps(header, allow_nan=False), file=report, flush=True)
        for name, settings in harbor.items():
            print(name, *(f'  {line}' for line in settings.lines()), sep='\n')
        tell(start_line(tasks, models, attempts, args.gate))
        try:
            screen_batch(
                tasks,
                run_attempt,
                record,
                spend=spend,
                concurrency=args.concurrency,
                manifest=manifest,
                grade_start=None if args.skip_start_state else partial(grade_start_state, dg),
                **config,
            )
            summary = {'type': 'summary', **spend.summary(), **policy_outcomes(rows)}
            print(json.dumps(summary, allow_nan=False), file=report, flush=True)
        finally:  # a screen that stopped early has spent money too
            print(*cost_lines(spend.summary(), priced=priced, max_spend=args.max_spend), sep='\n')
            difficulty = difficulty_line(
                rows, args.model, harbor=bool(harbor), effort=args.effort, agent=args.agent
            )
            if difficulty and not args.gate:  # What a gate shows is provisional.
                print(difficulty, *same_check_lines(rows), sep='\n')
            if cut_off := cut_off_line(rows):
                print(cut_off)
            sys.stdout.flush()
            for line in (*no_verdict_lines(rows), *ended_early_lines(rows)):
                print(line, file=sys.stderr)
    if all(attempt['score'] is None for row in rows for attempt in row['attempts']):
        sys.exit(2)  # nothing was measured
    tell(f'To see the runs, start deepgym console. Their report: {args.out}')
    # An agent inside the sandbox leaves no answer that could be settled.
    if not (args.host_relay or args.allow_model_credentials) and (line := how_to_settle(rows)):
        tell(line)
    if not args.gate:  # That one stops at a high reward, so compare refuses its report.
        tell(how_to_compare(args.out, rows))
