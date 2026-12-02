"""Command line entry point for screening a task set with one or two models."""

from __future__ import annotations

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

from deepgym.sandboxes import PROVIDERS


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('tasks', nargs='*', help='Registered task names or local task folders')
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


def run(args: argparse.Namespace) -> None:
    from deepgym import DeepGym, __version__
    from deepgym.cli import _guard_local_model_code
    from deepgym.console.job_agents import AGENTS, misfit
    from deepgym.console.schemas import CLI_AGENTS
    from deepgym.harbor import HarborEnvironment
    from deepgym.models import MultiTurnEnvironment
    from deepgym.screen import screen_task, validate_screen_config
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
    if bool(set(models.values()) & CLI_AGENTS) != args.allow_model_credentials:
        raise ValueError('CLI agents require --allow-model-credentials; other agents do not use it')
    if args.mode == 'local':
        _guard_local_model_code(args.mode, args.allow_local_exec)
    tasks = resolve_screen_tasks(args.tasks, suite=args.suite, harbor=args.harbor)
    for task_id, env in tasks.items():
        for kind in models.values():
            if problem := misfit(task_id, env, kind):
                raise ValueError(problem)
            if kind in CLI_AGENTS and args.mode == 'local':
                raise ValueError('CLI agents require an isolated sandbox provider')
        if isinstance(env, MultiTurnEnvironment) and env.desktop and args.mode != 'daytona':
            raise ValueError(f'{task_id}: desktop sessions require --mode daytona')
        if isinstance(env, HarborEnvironment):
            if args.mode == 'local' or (not env.image and args.mode not in ('apple', 'docker')):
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
        model: make_runner(dg, kind, allow_model_credentials=kind in CLI_AGENTS)
        for model, kind in models.items()
    }
    revision, dirty = deepgym_checkout()
    manifest = {name: environment_sha256(env) for name, env in tasks.items()}
    header = {
        'type': 'header',
        'schema_version': 1,
        'protocol': 'rule17-screen' if args.gate else 'reward-spread',
        'models': models,
        'primary_model': args.model,
        'provider': dg.backend,
        'attempts_per_model': attempts,
        'min_valid': config['min_valid'],
        'sampling': {'effort': 'maximum', 'output': 'provider maximum'},
        'deepgym_version': __version__,
        'deepgym_commit': revision,
        'dirty_checkout': dirty,
        'tasks': manifest,
    }
    # Flush each completed task so an interrupted batch retains its finished rows.
    with ExitStack() as stack:
        report = stack.enter_context(args.out.open('x', encoding='utf-8'))
        keep = stack.enter_context(args.keep.open('x', encoding='utf-8')) if args.keep else None
        print(json.dumps(header, allow_nan=False), file=report, flush=True)
        for name, env in tasks.items():
            row = screen_task(
                name,
                env,
                lambda task, model, number: runners[model](task, model, number),
                expected_sha256=manifest[name],
                **config,
            )
            print(json.dumps({'type': 'task', **row}, allow_nan=False), file=report, flush=True)
            if keep is not None and row['band'] == 'learnable':
                print(name, file=keep, flush=True)
            print(
                f'{name}\t{row["band"]}\t{row["valid"]} valid\t{row["no_verdict"]} without verdict'
                f'\tpass_rate={row["pass_rate"]}\treward_variance={row["reward_variance"]}'
            )
