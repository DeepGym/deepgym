"""Command line entry point for screening a task set with one or two models."""

from __future__ import annotations

import argparse
import json
from collections.abc import Collection
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING

from deepgym.sandboxes import PROVIDERS

if TYPE_CHECKING:
    from deepgym.agents import TokenPrices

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
    parser.add_argument('--agent', default='openai-completion', help='DeepGym agent harness name')
    parser.add_argument('--model', required=True, help='Model ID, preferably a pinned revision')
    parser.add_argument(
        '--mode', '--provider', required=True, choices=('local', 'daytona', *PROVIDERS)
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
        help='Allow the CLI agent to read its model provider credential in the sandbox',
    )
    parser.add_argument(
        '--host-relay',
        action='store_true',
        help="Keep the CLI agent's model credential on the host, which forwards its calls with "
        "its own key or login, as the host's CLI finds them",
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


def _list_prices(path: Path, models: Collection[str]) -> dict[str, TokenPrices]:
    """Read the list prices of the screened *models* from the caller's JSON file."""
    from pydantic import TypeAdapter

    from deepgym.agents import TokenPrices

    listed = TypeAdapter(dict[str, TokenPrices]).validate_json(path.read_bytes())
    if missing := [model for model in models if model not in listed]:
        raise ValueError(f'{path} lists no prices for {", ".join(missing)}')
    return {model: listed[model] for model in models}


def _usd(cost: float | None) -> str:
    """Write a cost to the millionth of a dollar; an unknown cost never reads as 0."""
    if cost is None:
        return 'unknown'
    dollars, fraction = f'{cost:.6f}'.split('.')
    return f'${dollars}.{fraction.rstrip("0").ljust(2, "0")}'


def _task_line(row: dict, *, priced: bool) -> str:
    """Sum up a finished task: its band, counts and policy stops, costs and attempts not run."""
    fields = [
        row['task_id'],
        row['band'],
        f'{row["valid"]} valid',
        f'{row["no_verdict"]} without verdict',
        f'pass_rate={row["pass_rate"]}',
        f'reward_variance={row["reward_variance"]}',
    ]
    if failures := row['policy_failures']:
        stops = ','.join(f'{reason}:{count}' for reason, count in sorted(failures.items()))
        fields.append(f'policy_failures={stops}')
    if row['truncated']:
        fields.append(f'truncated={row["truncated"]}')
    costs = [attempt['cost_usd'] for attempt in row['attempts']]
    if costs and (priced or any(cost is not None for cost in costs)):
        fields.append('costs=' + ','.join(_usd(cost) for cost in costs))
    if row['not_run']:
        fields.append(f'{len(row["not_run"])} {row["not_run"][0]["reason"]}')
    return '\t'.join(fields)


def _cost_lines(summary: dict, *, priced: bool, max_spend: float | None) -> list[str]:
    """Say what the screen cost and, when its spend limit kept attempts from starting, why."""
    ran, unknown = summary['attempts'], summary['unknown_cost_attempts']
    known = _usd(summary['known_cost_usd'])
    why = '; '.join(summary['unknown_cost_reasons'])  # a host login's reason, say
    unpriced = f'; attempts with no per-token price: {why}' if why else ''
    if not unknown:
        total = f'{known} (attempts: {ran})'
    elif unknown < ran:
        others = f'without a known cost: {unknown}, the others: {known}'
        total = f'unknown (attempts: {ran}, {others}{unpriced})'
    elif why:
        total = f'unknown (attempts: {ran}{unpriced})'
    elif priced:
        total = f'unknown (attempts: {ran}, without a known cost: {unknown})'
    else:
        total = f'unknown (attempts: {ran}, no --prices file)'
    lines = [f'Total cost: {total}']
    if summary['not_run']:
        limit = f'the limit of {_usd(max_spend)}'
        reached = _usd(summary['limit_reached_at_usd'])
        if unknown:
            why = f'an attempt has no known cost, so {limit} could not be checked'
        elif reached == known:
            why = f'{limit} was reached at {known}'
        else:
            running = f'with the attempts that were running, the total is {known}'
            why = f'{limit} was reached at {reached}; {running}'
        lines.append(f'Not run (spend limit): {summary["not_run"]} ({why})')
    return lines


def run(args: argparse.Namespace) -> None:
    from deepgym import DeepGym, __version__
    from deepgym.cli import _guard_local_model_code
    from deepgym.computer_use import desktop_requirement
    from deepgym.console.job_agents import AGENTS, check_harbor_job, misfit
    from deepgym.console.schemas import CLI_AGENTS
    from deepgym.core import harbor_strict
    from deepgym.harbor import HarborEnvironment
    from deepgym.models import MultiTurnEnvironment
    from deepgym.screen import policy_outcomes, validate_screen_config
    from deepgym.screen_batch import Spend, screen_batch
    from deepgym.screen_runner import make_runner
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
    chosen = (args.allow_model_credentials, args.host_relay)
    if chosen.count(True) != (1 if set(models.values()) & CLI_AGENTS else 0):
        raise ValueError(
            'CLI agents require --allow-model-credentials or --host-relay, one of them; other '
            'agents use neither'
        )
    if args.concurrency < 1:
        raise ValueError(f'--concurrency must be at least 1, got {args.concurrency}')
    if args.max_spend is not None and args.prices is None:
        raise ValueError('--max-spend needs --prices: without list prices no cost is known')
    prices = _list_prices(args.prices, models) if args.prices else None
    priced = prices is not None
    spend = Spend(args.max_spend)
    if args.mode == 'local':
        _guard_local_model_code(args.mode, args.allow_local_exec)
    tasks = resolve_screen_tasks(args.tasks, suite=args.suite, harbor=args.harbor)
    for kind in models.values():
        check_harbor_job(
            tasks.values(),
            kind,
            args.mode,
            strict=harbor_strict(),
            allow_model_credentials=args.allow_model_credentials,
        )
    for task_id, env in tasks.items():
        for kind in models.values():
            if problem := misfit(task_id, env, kind):
                raise ValueError(problem)
            if kind in CLI_AGENTS and args.mode == 'local':
                raise ValueError('CLI agents require an isolated sandbox provider')
        if isinstance(env, MultiTurnEnvironment) and (flags := desktop_requirement(env, args.mode)):
            raise ValueError(f'{task_id}: desktop sessions require {flags}')
        if isinstance(env, HarborEnvironment):
            if args.mode == 'local' or (
                not env.image and args.mode not in ('apple', 'docker', 'e2b')
            ):
                raise ValueError(f'{task_id}: Harbor needs a sandbox image this provider can boot')
    outputs = [args.out] if args.keep is None else [args.out, args.keep]
    if len({path.resolve() for path in outputs}) != len(outputs):
        raise ValueError('--out and --keep must name different files')
    for path in outputs:
        if path.exists():
            raise FileExistsError(f'Output already exists: {path}')
        path.parent.mkdir(parents=True, exist_ok=True)
    dg = DeepGym(mode=args.mode)
    runners = {
        model: make_runner(
            dg,
            kind,
            allow_model_credentials=kind in CLI_AGENTS and args.allow_model_credentials,
            host_relay=kind in CLI_AGENTS and args.host_relay,
            prices=prices[model] if prices else None,
        )
        for model, kind in models.items()
    }
    revision, dirty = deepgym_checkout()
    manifest = {name: environment_sha256(env) for name, env in tasks.items()}
    header = {
        'type': 'header',
        'schema_version': 2,
        'protocol': 'rule17-screen' if args.gate else 'reward-spread',
        'models': models,
        'primary_model': args.model,
        'provider': dg.backend,
        'attempts_per_model': attempts,
        'min_valid': config['min_valid'],
        'sampling': {'effort': 'maximum', 'output': 'provider maximum'},
        'concurrency': args.concurrency,
        'max_spend_usd': args.max_spend,
        'prices': {model: rates.model_dump() for model, rates in prices.items()}
        if prices
        else None,
        'deepgym_version': __version__,
        'deepgym_commit': revision,
        'dirty_checkout': dirty,
        'tasks': manifest,
    }
    with ExitStack() as stack:
        report = stack.enter_context(args.out.open('x', encoding='utf-8'))
        keep = stack.enter_context(args.keep.open('x', encoding='utf-8')) if args.keep else None

        rows: list[dict] = []

        def record(row: dict) -> None:
            # Flush each finished task so an interrupted screen retains its finished rows.
            print(json.dumps({'type': 'task', **row}, allow_nan=False), file=report, flush=True)
            rows.append(row)
            if keep is not None and row['band'] == 'learnable':
                print(row['task_id'], file=keep, flush=True)
            print(_task_line(row, priced=priced))

        print(json.dumps(header, allow_nan=False), file=report, flush=True)
        try:
            screen_batch(
                tasks,
                lambda task, model, number: runners[model](task, model, number),
                record,
                spend=spend,
                concurrency=args.concurrency,
                manifest=manifest,
                **config,
            )
            summary = {'type': 'summary', **spend.summary(), **policy_outcomes(rows)}
            print(json.dumps(summary, allow_nan=False), file=report, flush=True)
        finally:  # a screen that stopped early has spent money too
            print(*_cost_lines(spend.summary(), priced=priced, max_spend=args.max_spend), sep='\n')
