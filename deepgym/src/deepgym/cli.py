"""Command-line interface for DeepGym."""

from __future__ import annotations

import argparse
import contextlib
import io
import ipaddress
import json
import os
import socket
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from deepgym import (
    __version__,
    cli_build,
    cli_compare,
    cli_freeze,
    cli_interrupt,
    cli_list,
    cli_mode,
    cli_new,
    cli_register,
    cli_screen,
    cli_second_ai,
    cli_settle,
)
from deepgym.bwrap_help import way_out
from deepgym.cli_output import say
from deepgym.error_text import error_text
from deepgym.exceptions import DeepGymError
from deepgym.judge import ALLOW_UNSANDBOXED_ENV, local_isolation_kind, unsandboxed_allowed
from deepgym.models import DIFFICULTIES, Environment, RunResult
from deepgym.open_files import allow_many_open_files
from deepgym.text_reading import read_text
from deepgym.worker_pool import in_thread

if TYPE_CHECKING:
    from deepgym.dataset import DatasetSpec
    from deepgym.labels import Label
    from deepgym.qa.report import QAReport, QAStatus
    from deepgym.scanners import Finding
    from deepgym.traces import Trace


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='deepgym',
        description='DeepGym: managed RL training and evaluation infrastructure',
        epilog='Exits 0 if all is well, 1 if a gym or an answer is bad, and 2 if nothing was '
        'judged, also because the command was called wrongly. eval, run-batch and screen only '
        'measure: they exit 0 even if every answer is wrong.',
    )
    parser.add_argument('--version', action='version', version=f'deepgym {__version__}')
    sub = parser.add_subparsers(dest='command', required=True)
    cli_list.add_arguments(sub.add_parser('list', help='List registered environment names'))
    cli_register.add_arguments(
        sub.add_parser('register', help='List gym folders in DeepGym, or take one out')
    )
    cli_screen.add_arguments(
        sub.add_parser('screen', help='Measure reward spread across repeated attempts')
    )
    cli_compare.add_arguments(
        sub.add_parser(
            'compare',
            help='Say whether one run solves more than another, or whether that may be chance',
            description='A and B are two runs over the same tasks, such as one for each model: two '
            'reports of deepgym screen (screen.jsonl), or the traces of each in a folder or in a '
            'file from deepgym traces export --format jsonl. Exits 2 if no task could be compared.',
        )
    )

    # ── run ────────────────────────────────────────────────────────────
    run_p = sub.add_parser(
        'run',
        help='Run a single episode',
        description='Score one solution against an environment (ENV), or against a task and '
        'verifier (--task and --verifier). Exits 0 when the result is PASS, 1 when it is '
        'FAIL and 2 when the run got no verdict (ERROR).',
    )
    run_p.add_argument(
        'env',
        nargs='?',
        default=None,
        metavar='ENV',
        help='Environment folder (any existing directory) or registered environment name',
    )
    run_p.add_argument('--task', default=None, help='Task description / prompt')
    run_p.add_argument('--verifier', default=None, help='Path to verifier Python file')
    run_p.add_argument('--solution', required=True, help='Path to solution Python file')
    run_p.add_argument(
        '--timeout',
        type=int,
        default=None,
        help="Execution timeout in seconds (default: the environment's own, 30 without ENV)",
    )
    run_p.add_argument('--snapshot', default=None, help='Pre-built sandbox snapshot name')
    cli_mode.add_mode(run_p, default='auto')
    run_p.add_argument('--json', action='store_true', help='Print the whole result as JSON')

    # ── run-batch ─────────────────────────────────────────────────────
    batch_p = sub.add_parser('run-batch', help='Run a batch of solutions')
    batch_p.add_argument('--task', required=True, help='Task description / prompt')
    batch_p.add_argument('--verifier', required=True, help='Path to verifier Python file')
    batch_p.add_argument(
        '--solutions-dir', required=True, help='Directory containing solution files'
    )
    batch_p.add_argument('--timeout', type=int, default=30, help='Execution timeout in seconds')
    batch_p.add_argument('--max-parallel', type=int, default=10, help='Max concurrent runs')
    batch_p.add_argument('--snapshot', default=None, help='Pre-built sandbox snapshot name')
    cli_mode.add_mode(batch_p, default='auto')

    # ── eval ──────────────────────────────────────────────────────────
    eval_p = sub.add_parser('eval', help='Run an evaluation suite')
    eval_p.add_argument(
        '--suite',
        required=True,
        help=(
            f'Evaluation suite name: {", ".join(DIFFICULTIES)} (difficulty), '
            'coding, tool-use (type), all, '
            'or a family name like dynamic-programming'
        ),
    )
    eval_p.add_argument(
        '--solutions-dir', required=True, help='Directory containing solution files'
    )
    eval_p.add_argument('--max-parallel', type=int, default=100, help='Max concurrent runs')
    cli_mode.add_mode(eval_p, default='auto')

    # ── create ────────────────────────────────────────────────────────
    create_p = sub.add_parser(
        'create', help='Print an environment as JSON, ready to POST to /v1/environments'
    )
    create_p.add_argument('--name', required=True, help='Environment name')
    create_p.add_argument('--task', required=True, help='Task description / prompt')
    create_p.add_argument('--verifier', required=True, help='Path to verifier Python file')
    create_p.add_argument('--difficulty', choices=DIFFICULTIES)
    create_p.add_argument('--domain', default='coding', help='Task domain')
    create_p.add_argument('--tags', nargs='*', default=[], help='Freeform tags')

    # ── audit ─────────────────────────────────────────────────────────
    audit_p = sub.add_parser(
        'audit',
        help='Audit a verifier for reward hacking risk',
        description='Exits 0 when no attack got through and every one got a verdict, 1 if one '
        'got through, 2 if none did but some got no verdict.',
    )
    audit_p.add_argument('--task', required=True, help='Task description / prompt')
    audit_p.add_argument('--verifier', required=True, help='Path to verifier Python file')
    audit_p.add_argument('--benchmark', default='custom', help='Benchmark label for the audit')
    audit_p.add_argument('--verifier-id', default=None, help='Optional stable verifier identifier')
    audit_p.add_argument(
        '--strategies',
        nargs='*',
        default=None,
        help='Attacks to run (default: all but llm_attack, which calls a model)',
    )
    audit_p.add_argument(
        '--persist',
        action='store_true',
        help='Persist the audit result to the exploit database',
    )
    audit_p.add_argument(
        '--db-path',
        default=None,
        help='Optional SQLite path for persisted audits',
    )
    audit_p.add_argument('--json', action='store_true', help='Print machine-readable JSON only')

    # ── qa ────────────────────────────────────────────────────────────
    qa_p = sub.add_parser(
        'qa',
        help='Quality-gate environments before training on them',
        description='Exits 0 when the checked environments pass (skipped ones are neutral), '
        '1 if any fails, 2 if none fails but some are inconclusive or none could be checked. '
        'A Harbor task passes only with a shortcut of yours that scores 0, a script in its '
        'controls/must_zero folder.',
    )
    qa_p.add_argument(
        'envs',
        nargs='*',
        metavar='ENV',
        help='Registered environment or set names, or environment folders (any existing directory)',
    )
    qa_p.add_argument('--all', action='store_true', help='Check every registered environment')
    cli_mode.add_mode(qa_p)
    qa_p.add_argument(
        '--reruns', type=int, default=3, help='Extra reference runs for the determinism check'
    )
    qa_p.add_argument(
        '--model',
        default=None,
        help='Probe difficulty with this model via OPENAI_BASE_URL / OPENAI_API_KEY',
    )
    qa_p.add_argument(
        '--samples', type=int, default=8, help='Completions per environment for --model'
    )
    qa_p.add_argument(
        '--allow-local-exec',
        action='store_true',
        help='Let --model, and a control that is the run of a model, run model-generated code on '
        'this machine (--mode local or auto)',
    )
    qa_p.add_argument('--json', action='store_true', help='Print the reports as JSON')
    qa_p.add_argument(
        '--mutants',
        action='store_true',
        help='Also run mutants of the reference code or data; a surviving mutant fails the env',
    )
    qa_p.add_argument(
        '--answers',
        type=Path,
        metavar='FOLDER',
        help='Also grade the answers in FOLDER, written by somebody who has not seen the verifier: '
        'a file for each, named right, right_1, right_2_other_way if it is meant as right. They '
        'are kept, and graded by each later qa too',
    )
    qa_p.add_argument(
        '--second-ai',
        type=cli_second_ai.named,
        metavar='claude',
        help='Let Claude Code write answers first, right and wrong ones, without seeing the '
        'verifier: on your machine for a gym that takes patches, at E2B for a Harbor task. Its '
        'model provider gets the task and its solution. For another model than the usual one '
        'give its full name, such as claude-sonnet-5-6',
    )
    qa_p.add_argument(
        '--approve',
        action='store_true',
        help='If one environment folder passes, write its approval.json (needs --by)',
    )
    qa_p.add_argument('--by', default=None, metavar='NAME', help='Who approves, for --approve')

    cli_freeze.add_arguments(
        sub.add_parser(
            'freeze',
            help='List the files of a folder, and say later which of them were changed',
            description='List every file in a folder, such as a set of environments that goes to a '
            'customer, in its frozen.sha256, with a fingerprint of what the file holds (SHA-256). '
            'With --check, name each file that was changed, added or removed since, and exit 1 if '
            'there is one, or 2 if it could not compare them. It locks nothing.',
        )
    )
    cli_settle.add_arguments(
        sub.add_parser(
            'settle', help='Say what an answer is where its author and the verifier disagree'
        )
    )

    build_p = sub.add_parser(
        'build', help='Build a gym from real history with a coding agent', allow_abbrev=False
    )
    cli_build.add_arguments(build_p)

    # ── new ───────────────────────────────────────────────────────────
    new_p = sub.add_parser(
        'new',
        help='Scaffold a new environment folder',
        description='Create a working example environment to edit: task.md, verifier.py, '
        'a reference solution, a seeded case generator (variants.py) and metadata.json.',
    )
    cli_new.add_arguments(new_p)

    # ── check ─────────────────────────────────────────────────────────
    check_p = sub.add_parser(
        'check',
        help='Validate an environment and run its reference, empty and stub solutions',
        description='Validate an environment folder, then run its reference twice and an empty '
        'and a stub solution once. On a Harbor task folder (task.toml), only --mode e2b runs '
        'anything: it builds the task image, then grades solution/solve.sh, which must score '
        '1.0, and the empty answer, which must score 0.0, and keeps the logs; other modes only '
        'load the task. The name of a registered set checks every environment in it. Exits 0 '
        'when every check passes, 1 if any fails, 2 if some are inconclusive.',
    )
    check_p.add_argument(
        'path',
        metavar='ENV',
        help='Environment or Harbor task folder, or else a registered environment or set name',
    )
    cli_mode.add_mode(check_p)
    check_p.add_argument(
        '--logs',
        type=Path,
        metavar='DIR',
        help='Harbor task: folder for the build, solve and grade logs '
        '(default: ~/.deepgym/checks/TASK)',
    )

    # ── harbor ────────────────────────────────────────────────────────
    harbor_p = sub.add_parser(
        'harbor',
        help='Import Harbor tasks, or export envs as Harbor tasks',
        epilog='To see whether a task works, run deepgym check TASK --mode e2b. Before you train '
        'on it, run deepgym qa TASK --mode e2b.',
    )
    harbor_sub = harbor_p.add_subparsers(dest='harbor_command', required=True)
    import_p = harbor_sub.add_parser(
        'import', help='List and parse Harbor tasks; no image is built'
    )
    import_p.add_argument(
        'source', help='Task or dataset folder, git URL, or Hugging Face dataset (org/name)'
    )
    import_p.add_argument('--limit', type=int, default=None, help='Read at most N tasks')
    import_p.add_argument(
        '--register', metavar='NAME', default=None, help='Make parsed tasks loadable as NAME/TASK'
    )
    harbor_export_p = harbor_sub.add_parser(
        'export',
        help='Write environments as Harbor task folders',
        description='Write each environment as a Harbor task folder in --out and list it in '
        "the folder's manifest.json. A registered set, such as oss_python_fixes or a "
        'deepgym register --as name, stands for every environment in it. Exits 1 when one cannot '
        'be exported, and 2 when a name is wrong, or a task folder is there already or cannot be '
        'written.',
    )
    harbor_export_p.add_argument(
        'envs',
        nargs='*',
        metavar='ENV',
        help='Registered environment or set names, or folders',
    )
    harbor_export_p.add_argument(
        '--taskset', metavar='ID', help='Also export the environments of this DeepGym UI task set'
    )
    harbor_export_p.add_argument(
        '--db', default=None, help='DeepGym UI database (~/.deepgym/console.db)'
    )
    harbor_export_p.add_argument(
        '--out', required=True, help='Folder to write the task folders into'
    )
    harbor_grade_p = harbor_sub.add_parser(
        'grade',
        help='Grade patches and scripts on one build of a Harbor task',
        description='Build the task image once. Then apply each patch with git apply, or run each '
        "script as an agent's, in a fresh sandbox from that build and grade it in another, as a "
        "run does. Your image needs no git: E2B's build of it has one. "
        'A file that ends in .sh is a script, any other is a patch. If the answer is no '
        'patch, such as a report, give a script that writes it. For most tasks '
        'the second one starts from a snapshot of the first, a copy of its disk and memory, '
        'which E2B keeps as a template. Deletes every sandbox, snapshot and template it made, '
        'also on an error or Ctrl-C, and prints their ids. Exits 1 when a patch did not apply or '
        'the reference did not score 1, and 2 when an answer got no verdict, something could not '
        "be deleted or E2B can't be used.",
    )
    harbor_grade_p.add_argument('task', help='Harbor task folder')
    harbor_grade_p.add_argument(
        '--patch',
        action='append',
        default=[],
        metavar='FILE',
        help='Patch or script to grade; repeat for more. An empty file is the empty answer',
    )
    harbor_grade_p.add_argument(
        '--reference',
        metavar='FILE',
        help='Patch or script that is right: graded first, and it has to score 1. The solve.sh in '
        "the task's own solution/ brings the files beside it along",
    )
    harbor_grade_p.add_argument(
        '--mode', default='e2b', choices=['e2b'], help='Where the task runs (default: e2b)'
    )
    harbor_grade_p.add_argument(
        '--concurrency',
        type=int,
        default=4,
        metavar='N',
        help='Answers graded at once (default: 4)',
    )
    harbor_grade_p.add_argument('--json', action='store_true', help='Print the grades as JSON')

    # ── benchmark-audit ───────────────────────────────────────────────
    bench_p = sub.add_parser(
        'benchmark-audit',
        help='Audit benchmark split leakage and holdouts',
    )
    bench_p.add_argument(
        '--env-dir',
        required=True,
        help='Root directory containing task/verifier envs',
    )
    bench_p.add_argument('--benchmark', default=None, help='Benchmark label (defaults to dir name)')
    bench_p.add_argument('--seed', type=int, default=0, help='Deterministic split seed')
    bench_p.add_argument(
        '--public-eval-ratio',
        type=float,
        default=0.2,
        help='Fraction of environments assigned to public eval',
    )
    bench_p.add_argument(
        '--holdout-ratio',
        type=float,
        default=0.1,
        help='Fraction of environments assigned to private holdout',
    )
    bench_p.add_argument(
        '--canary-ratio',
        type=float,
        default=0.05,
        help='Fraction of environments assigned to canary',
    )
    bench_p.add_argument(
        '--split',
        action='append',
        default=[],
        help=(
            'Explicit split override in the form '
            'env_id=public_train|public_eval|private_holdout|canary'
        ),
    )
    bench_p.add_argument('--json', action='store_true', help='Print machine-readable JSON only')

    # ── traces ────────────────────────────────────────────────────────
    traces_p = sub.add_parser('traces', help='Export or scan recorded agent traces')
    traces_sub = traces_p.add_subparsers(dest='traces_command', required=True)
    export_p = traces_sub.add_parser(
        'export',
        help='Write traces as JSONL, Parquet or ATIF',
        description='Reads the DeepGym UI database and the traces directory unless --db or '
        '--traces names the sources. Traces without a verdict are exported flagged '
        'has_verdict=false, or left out with --only-valid.',
    )
    export_p.add_argument('--format', required=True, choices=['jsonl', 'parquet', 'atif'])
    export_p.add_argument('--out', required=True, help='Output file (a directory for atif)')
    export_p.add_argument(
        '--rows',
        default='trace',
        choices=['trace', 'rl'],
        help="'trace': whole traces (default); 'rl': one SFT/RL conversation per trace",
    )
    export_p.add_argument(
        '--only-valid', action='store_true', help='Leave out traces without a verdict'
    )
    export_p.add_argument('--db', default=None, help='DeepGym UI database (~/.deepgym/console.db)')
    export_p.add_argument(
        '--traces',
        nargs='+',
        default=None,
        metavar='PATH',
        help='Trace files or directories (~/.deepgym/traces or $DEEPGYM_TRACES_DIR)',
    )
    scan_p = traces_sub.add_parser(
        'scan',
        help='Run rule scanners over traces and print their findings, grouped',
        description='Reads traces as traces export does: --db and --traces name the sources. '
        '--config is a JSON list of one or more scanners, each {"kind": "pattern", ...} or '
        '{"kind": "protected_paths", ...}. Exits 2 when a scanner failed on a trace: that '
        'trace is not cleared.',
    )
    scan_p.add_argument('--config', required=True, help='JSON list of rule scanners')
    scan_p.add_argument('--out', default=None, help='Also write the whole report here as JSON')
    scan_p.add_argument(
        '--write-labels',
        action='store_true',
        help='Store a label per finding and per scan error in the DeepGym UI database: --db, '
        'else ~/.deepgym/console.db, created if missing',
    )
    scan_p.add_argument(
        '--db',
        default=None,
        help='DeepGym UI database to read traces from, and to store labels in '
        '(~/.deepgym/console.db)',
    )
    scan_p.add_argument(
        '--traces',
        nargs='+',
        default=None,
        metavar='PATH',
        help='Trace files or directories (~/.deepgym/traces or $DEEPGYM_TRACES_DIR)',
    )

    # ── dataset ───────────────────────────────────────────────────────
    dataset_p = sub.add_parser('dataset', help='Build and verify versioned trace datasets')
    dataset_sub = dataset_p.add_subparsers(dest='dataset_command', required=True)
    build_p = dataset_sub.add_parser(
        'build',
        help='Filter, deduplicate and split traces into a folder with a manifest',
        description='Reads traces as traces export does (the DeepGym UI database and the traces '
        'directory, or --db and --traces), and labels from that database, the default DeepGym '
        'UI database when it exists, and any --labels files. Prints how many traces were '
        'dropped for each reason, and the sha256 to publish.',
    )
    build_p.add_argument('--spec', required=True, help='DatasetSpec JSON: filters and splits')
    build_p.add_argument('--name', required=True, help='Dataset name')
    build_p.add_argument('--version', required=True, help='Dataset version')
    build_p.add_argument('--out', required=True, help='New or empty output directory')
    build_p.add_argument(
        '--format',
        nargs='+',
        default=['jsonl'],
        choices=['jsonl', 'parquet', 'atif'],
        help='Export formats (default jsonl)',
    )
    build_p.add_argument('--db', default=None, help='DeepGym UI database (~/.deepgym/console.db)')
    build_p.add_argument(
        '--traces',
        nargs='+',
        default=None,
        metavar='PATH',
        help='Trace files or directories (~/.deepgym/traces or $DEEPGYM_TRACES_DIR)',
    )
    build_p.add_argument(
        '--labels',
        nargs='+',
        default=[],
        metavar='PATH',
        help='Label JSONL files written by LabelStore.export_jsonl',
    )
    verify_p = dataset_sub.add_parser('verify', help='Check a dataset folder against its manifest')
    verify_p.add_argument('folder', help='Folder written by deepgym dataset build')
    verify_p.add_argument(
        '--sha256', default=None, help='The sha256 of manifest.json it was published with'
    )

    # ── serve ─────────────────────────────────────────────────────────
    serve_p = sub.add_parser('serve', help='Start the DeepGym API server')
    serve_p.add_argument('--host', default='127.0.0.1', help='Bind address')
    serve_p.add_argument('--port', type=int, default=8000, help='Port number')
    serve_p.add_argument('--reload', action='store_true', help='Enable auto-reload for development')
    serve_p.add_argument(
        '--allow-local-exec',
        action='store_true',
        default=False,
        help='Allow local code execution without Daytona sandboxes (dangerous)',
    )
    serve_p.add_argument(
        '--no-auth',
        action='store_true',
        default=False,
        help='Disable API key authentication (development only)',
    )

    # ── console ───────────────────────────────────────────────────────
    console_p = sub.add_parser(
        'console', aliases=['web'], help='Launch the DeepGym UI (web app + API)'
    )
    console_p.add_argument('--host', default='127.0.0.1', help='Bind address')
    console_p.add_argument('--port', type=int, default=8080, help='Port number')
    console_p.add_argument(
        '--allow-local-exec',
        action='store_true',
        default=False,
        help="Allow runs that execute solutions on this machine (mode 'local')",
    )
    console_p.add_argument(
        '--ui-dir',
        default=None,
        metavar='PATH',
        help='Serve this UI build (a folder with index.html) instead of the bundled UI '
        '(or set DEEPGYM_CONSOLE_UI_DIR)',
    )
    console_p.add_argument(
        '--datasets-dir',
        default=None,
        help='Folder the DeepGym UI builds datasets into (~/.deepgym/datasets)',
    )

    return parser


# ---------------------------------------------------------------------------
# Subcommand handlers
# ---------------------------------------------------------------------------


def _read_file_or_string(value: str) -> str:
    """Read value as a file path if it exists, otherwise return as-is.

    Exits 2 if value only names a file that is not there: nothing may be graded on its name.

    Args:
        value: A file path or literal string.

    Returns:
        File contents if the path exists, otherwise the original string.
    """
    if os.path.exists(value):  # Path.exists raises before Python 3.14 for code too long for a name
        return read_text(Path(value))
    if _names_a_file(value):
        print(
            f'Error: there is no file {value}. If that is the text itself, put it in a file.',
            file=sys.stderr,
        )
        sys.exit(2)
    return value


def _names_a_file(value: str) -> bool:
    """Whether *value* reads as a file's name: one word with the ending of a task's, a verifier's
    or an answer's file, or one that lies in a folder that is there. `1/2` is an answer,
    `print(10/2)` is code, and a task can end in "the bug in parser.py" or begin with
    "tests/test_a.py fails". A name in such a folder has a space only with one of the endings."""
    known = value.endswith(('.diff', '.jq', '.json', '.md', '.patch', '.py', '.txt'))
    folder, _, name = value.rpartition('/')  # No folder for `/help`: nobody keeps an answer in /.
    if len(value.split()) == 1 and known:
        return True
    return '\n' not in value and (known or ' ' not in name) and os.path.isdir(folder)


def _env_target(name: str) -> str | Path:
    """Return *name* as a folder Path if it is an existing directory, else as a registered name.

    Raises:
        ValueError: If *name* is a folder here and also a name the registry knows. A folder
            in the working directory never stands in for a registered environment unasked:
            its verifier runs on this machine.
    """
    from deepgym.registry import UnknownEnvironmentError, environment_dir

    path = Path(name)
    if not path.is_dir():
        return name
    try:
        environment_dir(name)
    except UnknownEnvironmentError:  # a path, or a name no registered environment has
        return path
    except ValueError:  # known to the registry but not loadable, or it fits several
        pass
    raise ValueError(
        f'{name} is both a folder here and a registered environment. Write ./{name} to use '
        'the folder, or run this command from another directory to use the registered '
        'environment.'
    )


def _set_members(name: str) -> list[str]:
    """Return the registered name of every environment in the set *name*. There is none for any
    other name, nor for a folder here, which :func:`_env_target` takes or refuses."""
    from deepgym.registry import entry_label, set_entries

    return [] if Path(name).is_dir() else [entry_label(entry) for entry in set_entries(name)]


def _registered_folder(name: str) -> Path:
    """Return the folder that the registered environment *name* loads from.

    Raises:
        ValueError: If the registry does not know *name*, will not load it, or has no folder.
    """
    from deepgym.registry import environment_dir

    if folder := environment_dir(str(_qa_target(name))):
        return folder
    raise ValueError(f'{name} is built in code and has no folder to check')


def _qa_target(name: str) -> str | Path:
    """Return *name* as :func:`_env_target` does, if it is a folder or the registry knows it.

    Raises:
        ValueError: As :func:`_env_target`, or if *name* is neither or the folder is no gym: a
            report on it would be taken for one on a gym that ran from a folder of that name.
    """
    from deepgym.registry import (
        UnknownEnvironmentError,
        entry_label,
        environment_dir,
        left_out,
        list_environments,
        refuse_no_gym,
    )

    target = _env_target(name)
    if isinstance(target, str):
        try:
            environment_dir(target)
        except UnknownEnvironmentError as exc:
            # Registered, but its folder is gone: the report says so.
            if target not in map(entry_label, list_environments()):
                raise ValueError(
                    left_out(target)
                    or f'{target} is neither a folder here nor a registered environment. '
                    'Run deepgym list to see the registered names.'
                ) from exc
        except ValueError:  # registered but not loadable, or it fits several: the report says so
            pass
    else:
        refuse_no_gym(target)
    return target


def _given_environment(args: argparse.Namespace, **settings: object) -> Environment:
    """The environment that --task and --verifier make. If the verifier is a file, no answer may
    read what lies beside it."""
    code = _read_file_or_string(args.verifier)
    env = Environment(task=_read_file_or_string(args.task), verifier_code=code, **settings)
    if not os.path.exists(args.verifier):
        return env
    return env.model_copy(update={'verifier_path': Path(args.verifier)}).with_verifier(code)


def _cmd_run(args: argparse.Namespace) -> None:
    from deepgym import cli_sets
    from deepgym.core import DeepGym
    from deepgym.harbor import HarborEnvironment
    from deepgym.harbor.settings import TaskSettings
    from deepgym.models import MultiTurnEnvironment
    from deepgym.registry import load_environment, load_environment_dir
    from deepgym.sandbox import error_result

    if channel := os.environ.get('DEEPGYM_BUILD_CHANNEL'):
        _run_in_a_build(args, Path(channel))
        return
    # ENV stands in for --task and --verifier: one form or the other, never a mix.
    has_env = args.env is not None
    if has_env == (args.task is not None) or has_env == (args.verifier is not None):
        print('Error: give either ENV or --task with --verifier', file=sys.stderr)
        sys.exit(2)

    notices = sys.stderr if args.json else sys.stdout  # --json keeps stdout pure JSON
    start = time.perf_counter()
    env = None
    try:
        solution = _read_file_or_string(args.solution)
        if has_env:
            targets = _set_members(args.env) or [_env_target(args.env)]
            if len(targets) > 1:
                raise ValueError(cli_sets.name_one(args.env, targets))
            target = targets[0]
            if isinstance(target, Path):
                print(f'Using the folder {target.resolve()}', file=notices)
                env = load_environment_dir(target)
            else:
                env = load_environment(target)
            if isinstance(env, MultiTurnEnvironment):  # No other run waits for this import.
                from deepgym.cli_next_steps import refuse_single_answers

                refuse_single_answers(env, target, args.mode)
            if isinstance(env, HarborEnvironment):
                print(*TaskSettings.from_task(env.harbor_task).lines(), sep='\n', file=notices)
        else:
            env = _given_environment(args)
        dg = DeepGym(mode=args.mode)
        if has_env and not isinstance(env, MultiTurnEnvironment):  # which takes no single answer
            cli_mode.warn_before_local_runs(dg, [target])
        given = {'timeout': args.timeout, 'snapshot': args.snapshot}
        env = env.model_copy(update={k: v for k, v in given.items() if v is not None})
        result = in_thread(dg.run, env, solution)
    except Exception as exc:
        # Nothing was judged, so this is an error and exit 2, never exit 1 like a FAIL.
        result = error_result(exc)
        if env is None and not args.json:  # Nothing ran either, so there is no result to show.
            print(f'Error: {result.output}', file=sys.stderr)
            sys.exit(2)
    _show_run(args, result, time.perf_counter() - start)


def _run_in_a_build(args: argparse.Namespace, channel: Path) -> None:
    """Let the build of the *channel* run an answer with a gym in its workspace, in its own mode."""
    from deepgym.factory.builder_preview import request_run
    from deepgym.sandbox import error_result

    others = (args.task, args.verifier, args.timeout, args.snapshot)
    if args.env is None or any(given is not None for given in others):
        raise ValueError(cli_new.IN_A_BUILD)
    wait = 'If a check or another answer is running, this one comes after it.'
    try:
        answer = _read_file_or_string(args.solution)
        if not args.json:
            print(wait, file=sys.stderr)
        result = request_run(channel, Path(args.env), answer)
    except (OSError, ValueError) as exc:
        if not args.json:
            raise
        result = error_result(exc)
    _show_run(args, result, result.execution_time_ms / 1000)  # Without its wait for a check.


def _show_run(args: argparse.Namespace, result: RunResult, elapsed: float) -> None:
    """Print the *result* of a run that took *elapsed* seconds, and exit by it."""
    if args.json:
        print(json.dumps(result.model_dump(mode='json'), indent=2))
    else:
        _print_run_result(result, elapsed)
    _exit_for(_verdict(result).split()[0].lower())  # the word shown: pass, fail or error


def _cmd_run_batch(args: argparse.Namespace) -> None:
    from deepgym.core import DeepGym

    env = _given_environment(args, timeout=args.timeout, snapshot=args.snapshot)
    solutions_dir = Path(args.solutions_dir)

    if not solutions_dir.is_dir():
        print(f'Error: {solutions_dir} is not a directory', file=sys.stderr)
        sys.exit(2)

    solution_files = sorted(solutions_dir.glob('*.py'))
    if not solution_files:
        print(f'Error: no .py files found in {solutions_dir}', file=sys.stderr)
        sys.exit(2)

    outputs = [f.read_text(encoding='utf-8') for f in solution_files]

    dg = DeepGym(mode=args.mode)
    start = time.perf_counter()
    batch = dg.run_batch(env, outputs, max_parallel=args.max_parallel)
    elapsed = time.perf_counter() - start

    _print_batch_result(batch, solution_files, elapsed)
    _exit_if_unjudged(batch.results)


def _exit_if_unjudged(results: Sequence[RunResult]) -> None:
    """Exit with 2 if none of *results* has a verdict, as with a key that the provider refuses."""
    if not any(result.has_verdict for result in results):
        sys.exit(2)


def _cmd_eval(args: argparse.Namespace) -> None:
    from deepgym.core import DeepGym

    solutions_dir = Path(args.solutions_dir)
    if not solutions_dir.is_dir():
        print(f'Error: {solutions_dir} is not a directory', file=sys.stderr)
        sys.exit(2)

    model_outputs: dict[str, str] = {}
    for f in sorted(solutions_dir.iterdir()):
        if not f.is_file() or f.suffix not in {'.py', '.jq'}:
            continue
        if f.stem in model_outputs:
            raise ValueError(f'Multiple solutions for {f.stem!r} in {solutions_dir}')
        model_outputs[f.stem] = f.read_text(encoding='utf-8')

    if not model_outputs:
        print(f'Error: no .py or .jq files found in {solutions_dir}', file=sys.stderr)
        sys.exit(2)

    dg = DeepGym(mode=args.mode)
    start = time.perf_counter()
    result = dg.eval(args.suite, model_outputs, max_parallel=args.max_parallel)
    elapsed = time.perf_counter() - start

    _print_eval_result(result, elapsed)
    named = zip(result.env_names or [], result.results)
    runs = [run for name, run in named if name in model_outputs]
    if not runs:
        said = f'none of the files in {solutions_dir} names an environment of {args.suite}'
        print(f'Error: {said}', file=sys.stderr)
    _exit_if_unjudged(runs)


def _cmd_create(args: argparse.Namespace) -> None:
    env = Environment(
        name=args.name,
        task=_read_file_or_string(args.task),
        verifier_code=_read_file_or_string(args.verifier),
        domain=args.domain,
        tags=args.tags,
        **({'difficulty': args.difficulty} if args.difficulty else {}),
    )
    unstated = {'difficulty'} - env.model_fields_set
    print(json.dumps(env.model_dump(mode='json', exclude=unstated), indent=2))
    print(
        'Not saved anywhere: POST it to /v1/environments to register it on a server.',
        file=sys.stderr,
    )


def _cmd_audit(args: argparse.Namespace) -> None:
    from deepgym.core import DeepGym
    from deepgym.reward_qa import RewardAuditor

    env = _given_environment(args)
    auditor = RewardAuditor(DeepGym(mode='local'))
    report = auditor.audit(
        env,
        verifier_id=args.verifier_id or '',
        benchmark=args.benchmark,
        strategies=args.strategies,
        persist=args.persist,
        db_path=Path(args.db_path) if args.db_path else None,
    )

    if args.json:
        print(json.dumps(report.model_dump(), indent=2))
    else:
        _print_verifier_audit(report)
    qa_status: dict[str, QAStatus] = {
        'robust': 'pass',
        'exploitable': 'fail',
        'inconclusive': 'inconclusive',
    }
    _exit_for(qa_status[report.status])


def _cmd_qa(args: argparse.Namespace) -> None:
    from deepgym import cli_answers, cli_marks, cli_sets
    from deepgym.cli_next_steps import next_steps, refuse_single_answers
    from deepgym.cli_running import Running, tell
    from deepgym.core import DeepGym
    from deepgym.factory.approval import approve, content_hashes, missing_evidence, snapshot
    from deepgym.factory.check import lint_env
    from deepgym.harbor.settings import ignored_keys
    from deepgym.qa import QAOptions, client_from_env, format_table, run_qa, write_report
    from deepgym.qa.answer_questions import QUESTIONS, questions_beside, write_questions
    from deepgym.qa.answers import open_questions
    from deepgym.qa.failed_cases import (
        FAILED_CASES,
        failed_cases,
        listed_as,
        write_failed_cases,
    )
    from deepgym.qa.outage import QAClient
    from deepgym.qa.report import overall
    from deepgym.qa.run_answers import commands_of_a_model
    from deepgym.registry import entry_label, list_environments

    if channel := os.environ.get('DEEPGYM_BUILD_CHANNEL'):
        from deepgym.factory.builder_preview import request_preview

        if (
            len(args.envs) != 1
            or args.all
            or args.approve
            or args.by
            or args.model
            or args.answers
            or args.second_ai
            or args.reruns != 3
            or args.samples != 8
            or args.allow_local_exec
        ):
            raise ValueError(cli_new.IN_A_BUILD)
        if not args.json:  # Said now, since a command that is killed has no last word.
            print(
                'If this command is stopped before it is done, the check goes on. Run the same '
                'command again for its report: you get it if the gym and SOURCE.md are as they '
                'were when the check began.',
                file=sys.stderr,
            )
        report, listed = request_preview(Path(channel), Path(args.envs[0]), args.mode)
        # Saved by the folder it tested, as a folder's report is below; printed without it.
        folder = str(Path(args.envs[0]).resolve())
        path = write_report(report.model_copy(update={'folder': folder}))
        cases = write_failed_cases(listed, path)
        print(json.dumps([report.model_dump(mode='json')]) if args.json else format_table([report]))
        if cases and not args.json:
            print(f'{FAILED_CASES}: {cases}')
        _exit_for(report.status)
        return

    of_sets: set[str | Path] = set()
    if args.all:
        targets: list[str | Path] = [entry_label(entry) for entry in list_environments()]
    else:
        targets = []
        for name in args.envs:
            members = _set_members(name)
            of_sets.update(members)
            targets += members or [_qa_target(name)]
        targets = list(dict.fromkeys(targets))  # one that two sets have is run once
    if not targets:
        print('Error: name at least one environment or pass --all', file=sys.stderr)
        sys.exit(2)
    if args.reruns < 0 or args.samples < 2:
        print('Error: --reruns must be >= 0 and --samples >= 2', file=sys.stderr)
        sys.exit(2)
    if args.approve and not (args.by and len(targets) == 1 and isinstance(targets[0], Path)):
        print(
            'Error: --approve needs --by NAME and exactly one environment folder', file=sys.stderr
        )
        sys.exit(2)
    if args.approve and args.reruns < 1:
        print('Error: --approve needs --reruns 1 or more to check determinism', file=sys.stderr)
        sys.exit(2)
    if (args.answers or args.second_ai) and len(targets) != 1:
        option = '--answers' if args.answers else '--second-ai'
        print(f'Error: {option} needs exactly one environment', file=sys.stderr)
        sys.exit(2)
    folders = {str(gym): found for gym in targets if (found := cli_mode.folder_of(gym))}
    if args.mode in ('local', 'auto'):
        runs = filter(None, map(commands_of_a_model, folders.values()))
        if what := '--model' if args.model else next((control for control, _ in runs), None):
            _guard_local_model_code(args.mode, args.allow_local_exec, what)

    notices = sys.stderr if args.json else sys.stdout  # --json keeps stdout pure JSON
    if args.answers or args.second_ai:
        with _at_fault():  # A gym that does not load is bad, whatever is given for it.
            env = cli_answers.loaded(targets[0])
    if args.answers:
        refuse_single_answers(env, targets[0], args.mode)
        print(cli_answers.keep(args.answers, targets[0]), file=notices)
    for target in targets:
        if isinstance(target, Path):
            print(f'Using the folder {target.resolve()}', file=notices)
    for warning in ignored_keys(folders):
        print(warning, file=notices)
    whole_sets = args.all or len(targets) > len(args.envs)
    if whole_sets:
        print(
            f'Checking {len(targets)} environments. The table follows once all are done.',
            file=notices,
        )
    client = client_from_env(args.model) if args.model else None
    dg = DeepGym(mode=args.mode)
    cli_mode.warn_before_local_runs(dg, targets)
    after: list[str] = []
    last: list[str] = []
    running = Running(notices)
    if args.second_ai:
        last = cli_second_ai.ask(
            targets[0], args.second_ai, dg, lambda s: print(s, file=notices, flush=True), running
        )
    options = QAOptions(
        reruns=args.reruns,
        client=client,
        samples=args.samples,
        mutants=args.mutants,
        watch=running,
    )
    with contextlib.ExitStack() as stack:
        stack.callback(running.end)
        folder = targets[0]
        named = targets
        if args.approve:
            # QA runs on a private copy, so the approval names exactly the files tested.
            with _at_fault(DeepGymError):  # It may hold no link, say.
                targets = [stack.enter_context(snapshot(folder))]
                tested = content_hashes(targets[0])
        if not whole_sets:
            tell('Running the checks. That can take many minutes.')
        reports, saved, cases, asked = [], [], [], []
        for target, origin in zip(targets, named):
            asking = QAClient(dg)
            answers, said = cli_answers.kept(origin)
            if answers and not (args.answers or args.second_ai):
                said.append(f'Graded too: the answers in {answers[0].parent}')
            for line in said:
                print(line, file=notices)
            held = cli_marks.files_of(origin, answers)
            report = run_qa(target, asking, options.model_copy(update={'answers': answers}))
            report, changed = cli_marks.since(origin, held, report)
            reports.append(report)
            if isinstance(origin, Path):
                # Only the saved copy names the user's folder: --json output and an
                # approval, which is shared, hold no local path.
                report = report.model_copy(update={'folder': str(origin.resolve())})
            saved.append(write_report(report))
            text = open_questions(report)
            asked.append(None if text is None else write_questions(text, saved[-1]))
            # None after an outage: it graded nothing, and an earlier report may still stand. Nor
            # does any other run that graded nothing take the list that open questions name.
            graded = any(run.has_verdict for c in report.checks for run in c.graded.values())
            stays = text is None and not graded and questions_beside(saved[-1]).is_file()
            keep = report.outage or stays
            cases.append(None if keep else write_failed_cases(failed_cases(report), saved[-1]))
            of = f'{report.environment}: ' if len(targets) > 1 else ''
            after += [f'{of}{line}' for line in changed]
            if asking.provider_down:
                break
        unproven = missing_evidence(reports[0])
        approval = None
        if args.approve and reports[0].passed and not unproven:
            if content_hashes(targets[0]) != tested:
                raise DeepGymError('the copy QA ran on changed during QA; nothing approved')
            approval = approve(folder, reports[0], args.by, tested, lint_env(targets[0]))

    kept = _kept_reports(reports, saved)
    if args.json:
        print(json.dumps([report.model_dump(mode='json') for report in reports], indent=2))
        # Said here too, as a pass renews what the next change is held against.
        for line in [*after, *last]:
            print(line, file=notices)
    else:
        print(format_table(reports))
        if whole_sets:
            print(f'Reports saved in {saved[0].parent}')
            # The folder holds those of others too.
            if lists := [(r, path) for r, path in zip(reports, cases) if path]:
                report, path = next((one for one in lists if one[0].status == 'fail'), lists[0])
                have = f'{len(lists)} of {len(reports)}'
                said = f'beside the reports, such as {path.name} ({have} have one)'
                print(f'{listed_as(report)}: {said}')
            if waiting := [*filter(None, asked)]:
                name, have = waiting[0].name, f'{len(waiting)} of {len(reports)}'
                print(f'{QUESTIONS}: beside the reports, such as {name} ({have} have one)')
            for line in after:
                print(line)
        else:
            for path in saved:
                if path not in kept:
                    print(f'Report saved: {path}')
            for report, path in zip(reports, cases):
                if path:
                    print(f'{listed_as(report)}: {path}')
            for line in after:  # Before what is left to settle, which it helps with.
                print(line)
            for path in filter(None, asked):
                print(f'{QUESTIONS}: {path}')
            for line in last:  # What to read before anything else is done.
                print(line)
            for report, target in zip(reports, named):
                of = f'{report.environment}: ' if len(named) > 1 else ''
                for step in next_steps(report, target, args):
                    print(f'{of}{step}')
    for path, earlier in kept.items():
        what = f'{earlier.status} of {earlier.created_at:%Y-%m-%d %H:%M %Z}'
        why = 'since this run could not decide for want of a sandbox'
        print(f'Report kept: {path} ({what}), {why}', file=notices)
    for report, target in zip(reports, named):
        if report.status == 'skip' and not args.all:
            so = ', so the set is undecided' if target in of_sets else ''
            why = report.checks[0].details
            print(f'Skipped{so}: {report.environment}, {why}', file=notices)
    if unrun := named[len(reports) :]:
        print(cli_sets.not_run(unrun), file=notices)
    if approval is not None:
        print(f'Approved: {approval}', file=sys.stderr)
        if not_run := reports[0].not_run:
            print(f'Checks that did not run: {", ".join(not_run)}', file=sys.stderr)
    elif args.approve and reports[0].passed:
        print(f'Not approved: needed checks did not run: {", ".join(unproven)}', file=sys.stderr)
        sys.exit(2)
    elif args.approve:
        print(f'Not approved: QA result is {reports[0].status}', file=sys.stderr)
    # One that QA skips was not checked, so its set is undecided, as `check` has it.
    _exit_for(
        overall(
            'inconclusive' if report.status == 'skip' and target in of_sets else report.status
            for report, target in zip(reports, named)
        )
    )


def _cmd_settle(args: argparse.Namespace) -> None:
    if os.environ.get('DEEPGYM_BUILD_CHANNEL'):  # An agent's word settles nothing.
        raise ValueError(cli_new.IN_A_BUILD)
    cli_settle.run(args, _qa_target(args.env))


def _kept_reports(reports: Sequence[QAReport], saved: Sequence[Path]) -> dict[Path, QAReport]:
    """The earlier reports that the *saved* files still hold, since only the provider kept the run
    of QA after them from deciding (see :func:`~deepgym.qa.report.write_report`)."""
    from deepgym.qa.report import read_report

    kept = {}
    for report, path in zip(reports, saved):
        held = read_report(path) if report.outage else None
        if held and held.created_at != report.created_at:
            kept[path] = held
    return kept


def _exit_for(status: QAStatus | Literal['error']) -> None:
    """Exit 1 on 'fail'; 2 on 'inconclusive', 'skip' or 'error' (not everything was verified)."""
    if status != 'pass':
        sys.exit(1 if status == 'fail' else 2)


@contextlib.contextmanager
def _at_fault(*errors: type[Exception]) -> Iterator[None]:
    """Exit 1, as where a check fails, if what is to be judged is broken itself: one of its files
    cannot be read, or one of *errors* says so."""
    broken: tuple[type[Exception], ...] = (OSError, ValueError, *errors)
    try:
        yield
    except broken as exc:
        print(f'Error: {error_text(exc)}', file=sys.stderr)
        sys.exit(1)


def _cmd_check(args: argparse.Namespace) -> None:
    from deepgym import cli_sets
    from deepgym.core import DeepGym
    from deepgym.factory.check import check_env, lint_env
    from deepgym.factory.slips import slips
    from deepgym.qa.report import format_checks, overall
    from deepgym.registry import load_environment_dir, refuse_no_gym, set_entries
    from deepgym.verifier_lint import ADVISORY_NOTE

    if os.environ.get('DEEPGYM_BUILD_CHANNEL'):
        raise ValueError(cli_new.IN_A_BUILD)
    path = Path(args.path)
    if not path.is_dir():
        names = _set_members(args.path) or [args.path]
        if len(names) > 1:
            _exit_for(cli_sets.check_set(names, args.mode, args.logs))
            return
        path = _registered_folder(names[0])
        print(f'Using the folder {path}')
    elif not any((path / name).exists() for name in ('task.md', 'task.toml')):
        if set_entries(args.path):
            _env_target(args.path)  # no gym, but the name of a set: an error, as in qa and run
    refuse_no_gym(path)
    if args.mode == 'e2b' and (path / 'task.toml').is_file():
        from deepgym.harbor import check_cli

        with _at_fault():
            load_environment_dir(path)
        _exit_for(check_cli.run(path, args.logs))
        return
    dg = DeepGym(mode=args.mode)
    cli_mode.warn_before_local_runs(dg, [path])
    checks = check_env(path, dg)
    print(format_checks(checks))
    if found := slips(path, checks, dg):
        print('\nwarnings (none changes the result)')
        print('\n'.join(f'  warning: {slip}' for slip in found))
    if warnings := lint_env(path):
        print(f'\nwarnings ({ADVISORY_NOTE})')
        print('\n'.join(f'  warning: {warning}' for warning in warnings))
    _exit_for(overall(check.status for check in checks))


def _guard_local_model_code(mode: str, allowed: bool, what: str | Path = '--model') -> None:
    """Exit unless the user opted in to running model-generated code on this machine, as *what*
    does.

    'auto' counts as local because it silently falls back to local execution. With the
    opt-in but no sandbox-exec or bwrap, exit too, unless the user also allowed running
    unsandboxed (:data:`~deepgym.judge.ALLOW_UNSANDBOXED_ENV`); then warn and continue.
    """
    if not allowed:
        print(
            f'Error: {what} runs model-generated code, and --mode {mode} can run it on this '
            'machine. Use a sandboxed mode (--mode docker, apple, daytona, modal or e2b), '
            'or pass --allow-local-exec to accept the risk.',
            file=sys.stderr,
        )
        sys.exit(2)
    if local_isolation_kind() == 'none':
        if not unsandboxed_allowed():
            otherwise = f'use a sandboxed mode, or set {ALLOW_UNSANDBOXED_ENV}=1 to accept the risk'
            print(
                'Error: no working sandbox-exec or bwrap on this machine, so model-generated '
                f'code would run unsandboxed and could read your files. {way_out(otherwise)}.',
                file=sys.stderr,
            )
            sys.exit(2)
        print(
            'WARNING: no sandbox-exec or bwrap on this machine. Model-generated code will run '
            'with only process separation and can read your files.',
            file=sys.stderr,
        )


def _cmd_harbor(args: argparse.Namespace) -> None:
    if args.harbor_command == 'import':
        _harbor_import(args)
    elif args.harbor_command == 'grade':
        from deepgym.harbor import grade_cli

        grade_cli.run(args)
    else:
        _harbor_export(args)


def _harbor_import(args: argparse.Namespace) -> None:
    """Print one line per task folder, then a parsed task's settings and warnings; register
    the parsed ones if asked; exit 1 if any fail. No image is built."""
    from deepgym.harbor import check_tasks, dataset_root, register_tasks, task_dirs
    from deepgym.harbor.settings import TaskSettings

    if args.limit is not None and args.limit < 1:
        print('Error: --limit must be >= 1', file=sys.stderr)
        sys.exit(2)
    dirs = task_dirs(dataset_root(args.source))[: args.limit]
    if not dirs:
        print(f'Error: no Harbor tasks (task.toml folders) in {args.source}', file=sys.stderr)
        sys.exit(2)
    width = max(len(task_dir.name) for task_dir in dirs)
    valid: list[Path] = []
    for check in check_tasks(dirs):
        task = check.task
        if task is None:
            print(f'  FAIL  {check.folder.name:{width}}  {check.error}')
            continue
        valid.append(check.folder)
        image = task.docker_image or ('environment/Dockerfile' if task.dockerfile else 'none')
        solution = 'yes' if task.solution else 'no'
        print(f'  ok    {task.name:{width}}  image={image}  solution={solution}')
        for line in TaskSettings.from_task(task).lines():
            print(f'        {line}')
    print(
        f'\n{len(valid)} of {len(dirs)} tasks parsed; no image was built. '
        'deepgym check TASK_FOLDER --mode e2b builds and grades one.'
    )
    if args.register and valid:
        registry = register_tasks(args.register, valid)
        print(f'Registered in {registry}: load_environment("{args.register}/{valid[0].name}")')
    if len(valid) < len(dirs):
        sys.exit(1)


def _harbor_export(args: argparse.Namespace) -> None:
    """Print each new task folder, then why any environment did not export. Exit 1 if one of these
    is at fault, and 2 if only its name was wrong or its task could not be written."""
    from deepgym.console.db import DEFAULT_DB_PATH
    from deepgym.console.taskset_store import taskset_environments
    from deepgym.harbor.export import git_note
    from deepgym.harbor.export_set import export_set
    from deepgym.registry import UnknownEnvironmentError

    if not args.envs and args.taskset is None:
        print('Error: name the environments to export, or a --taskset', file=sys.stderr)
        sys.exit(2)
    targets = [target for name in args.envs for target in _set_members(name) or [_env_target(name)]]
    if args.taskset is not None:
        db = Path(args.db) if args.db else DEFAULT_DB_PATH
        targets += taskset_environments(args.taskset, db)
    out = Path(args.out)
    exported, failed = export_set(targets, out)
    for task in exported:
        print(out / task.folder)
        if note := git_note(out / task.folder):
            print(note, file=sys.stderr)
    for target, error in failed.items():
        print(f'Not exported: {target}: {error}', file=sys.stderr)
    if failed:
        call = (UnknownEnvironmentError, OSError)
        sys.exit(2 if all(isinstance(error, call) for error in failed.values()) else 1)


def _cmd_benchmark_audit(args: argparse.Namespace) -> None:
    from deepgym.benchmark_ops import build_benchmark_audit, load_environments_from_dir

    root = Path(args.env_dir)
    if not root.is_dir():
        print(f'Error: {root} is not a directory', file=sys.stderr)
        sys.exit(2)

    environments = load_environments_from_dir(root)
    if not environments:
        print(f'Error: no environments found under {root}', file=sys.stderr)
        sys.exit(2)

    report = build_benchmark_audit(
        environments,
        benchmark=args.benchmark or root.name,
        provenance='filesystem',
        seed=args.seed,
        public_eval_ratio=args.public_eval_ratio,
        holdout_ratio=args.holdout_ratio,
        canary_ratio=args.canary_ratio,
        split_overrides=_parse_split_overrides(args.split),
    )

    if args.json:
        print(json.dumps(report.model_dump(), indent=2))
        return
    _print_benchmark_audit(report)


def _trace_sources(args: argparse.Namespace) -> tuple[Path | None, list[Path], int]:
    """Return the console database and trace files ``--db`` and ``--traces`` name (or the
    defaults), and how many other .jsonl files the trace directories hold.

    Exits if a named source doesn't exist.
    """
    from deepgym.console.db import DEFAULT_DB_PATH
    from deepgym.traces import is_trace_file, traces_dir

    if args.db is None and args.traces is None:
        db = DEFAULT_DB_PATH if DEFAULT_DB_PATH.exists() else None
        paths = [path for path in [traces_dir()] if path.exists()]
    else:
        db = Path(args.db) if args.db else None
        paths = [Path(path) for path in args.traces or []]
        missing = [str(path) for path in [db, *paths] if path and not path.exists()]
        if missing:
            print(f'Error: not found: {", ".join(missing)}', file=sys.stderr)
            sys.exit(2)

    # In a directory, read only trace files: an export written there must not break the next.
    found = [sorted(path.glob('*.jsonl')) if path.is_dir() else [path] for path in paths]
    files = [file for path, group in zip(paths, found) for file in group
             if not path.is_dir() or is_trace_file(file)]  # fmt: skip
    return db, files, sum(map(len, found)) - len(files)


def _read_traces(db: Path | None, files: Sequence[Path]) -> tuple[list[Trace], int, int]:
    """Return one copy of each trace in *db* and *files*, how many console episodes were
    recorded without a trace, and how many copies of a trace were merged into another.

    Exits if copies of a trace disagree, or there are no traces.
    """
    from deepgym.console.episode_store import read_traces
    from deepgym.traces import load_trace, merge_copies

    traces, untraced = read_traces(db) if db else ([], 0)
    traces += [load_trace(file) for file in files]
    # A trace can be both on disk and in the console: keep the copy that got furthest.
    unique = merge_copies(traces)
    if not unique:
        print('Error: no traces found', file=sys.stderr)
        sys.exit(2)
    return unique, untraced, len(traces) - len(unique)


def _print_unread(untraced: int, others: int) -> None:
    if untraced:
        print(f'  {untraced} DeepGym UI episodes were recorded without a trace and not read')
    if others:
        print(f'  {others} .jsonl files in the traces directories are not traces and were not read')


def _refuse_input(out: Path, db: Path | None, files: Sequence[Path]) -> None:
    """Exit if *out* is one of the trace sources."""
    if out.exists() and any(out.samefile(source) for source in [db, *files] if source):
        print(f'Error: {out} is one of the inputs; write elsewhere', file=sys.stderr)
        sys.exit(2)


def _cmd_traces(args: argparse.Namespace) -> None:
    from deepgym.traces import export_traces

    if args.traces_command == 'scan':
        _traces_scan(args)
        return
    db, files, others = _trace_sources(args)
    out = Path(args.out)
    _refuse_input(out, db, files)

    unique, untraced, _ = _read_traces(db, files)
    report = export_traces(
        sorted(unique, key=lambda trace: trace.provenance.started_at),
        args.format,
        out,
        rows=args.rows,
        only_valid=args.only_valid,
    )
    print(f'Wrote {report.written} of {len(unique)} traces to {args.out}')
    for reason, count in report.skipped.items():
        print(f'  skipped {count}: {reason}')
    if report.logprobs_incomplete:
        print(
            f'  {report.logprobs_incomplete} rows have logprobs_complete false '
            '(a reply without token ids or logprobs, or no reply)'
        )
    _print_unread(untraced, others)


def _traces_scan(args: argparse.Namespace) -> None:
    from deepgym.console.db import DEFAULT_DB_PATH
    from deepgym.console.label_store import LabelStore
    from deepgym.scanners import finding_labels, group_findings, load_rule_scanners, scan_traces

    scanners = load_rule_scanners(Path(args.config).read_text(encoding='utf-8'))
    db, files, others = _trace_sources(args)
    if args.out:
        _refuse_input(Path(args.out), db, files)
    traces, untraced, _ = _read_traces(db, files)
    report = scan_traces(traces, scanners)
    groups = group_findings(report.findings)
    print(
        f'Scanned {len(traces)} traces with {len(scanners)} scanners: '
        f'{len(report.findings)} findings in {len(groups)} groups, {len(report.errors)} errors'
    )
    for group in groups:
        first = group.findings[0]
        print(
            f'  {group.scanner}: {first.message} ({len(group.findings)} in {group.traces} traces)'
        )
        for finding in group.findings:
            print(f'    {_citation(finding)}')
    for error in report.errors:
        print(f'  error: {error.scanner} on {error.trace_id}: {error.error}', file=sys.stderr)
    if args.out:
        Path(args.out).write_text(f'{report.model_dump_json(indent=2)}\n', encoding='utf-8')
        print(f'  wrote the report to {args.out}')
    if args.write_labels:
        path = Path(args.db) if args.db else DEFAULT_DB_PATH
        stored = LabelStore(path).add_many(finding_labels(report))
        print(
            f'  stored {len(stored)} labels ({len(report.findings)} findings, '
            f'{len(report.errors)} scan errors) in {path} (group_id {report.run_id})'
        )
    _print_unread(untraced, others)
    if report.errors:
        sys.exit(2)


def _citation(finding: Finding) -> str:
    """Where *finding* is: trace, step, text, span and quote, as far as it says."""
    parts = [finding.trace_id]
    if finding.step is not None:
        parts.append(f'step {finding.step}')
    if finding.field is not None:
        parts.append(finding.field)
    if finding.span is not None:
        parts.append(f'[{finding.span[0]}:{finding.span[1]}] {finding.quote!r}')
    return f'{" ".join(parts)} ({finding.severity})'


def _cmd_dataset(args: argparse.Namespace) -> None:
    from deepgym.dataset import (
        DatasetSpec,
        build_dataset,
        checked_write,
        manifest_sha256,
        verify_dataset,
        write_dataset,
    )

    if args.dataset_command == 'verify':
        folder = Path(args.folder)
        if not (folder / 'manifest.json').exists():
            raise ValueError(f'{folder} is no dataset: it has no manifest.json')
        with _at_fault(DeepGymError):
            manifest = verify_dataset(folder, sha256=args.sha256)
        about = f'{manifest.name} {manifest.version}, {len(manifest.entries)} traces'
        if args.sha256:
            print(f'{folder} matches the published sha256 {args.sha256.lower()}: {about}')
        else:
            print(
                f'{folder} is self-consistent ({about}), but was not checked against a published '
                f'sha256: pass --sha256. Its manifest.json has sha256 {manifest_sha256(folder)}'
            )
        return

    spec = DatasetSpec.model_validate_json(Path(args.spec).read_text(encoding='utf-8'))
    out = Path(args.out)
    checked_write(out, name=args.name, version=args.version, formats=args.format)
    db, files, others = _trace_sources(args)
    traces, untraced, merged = _read_traces(db, files)
    labels, episodes, label_sources = _read_labels(db, [Path(path) for path in args.labels])
    dataset = build_dataset(
        traces,
        spec,
        labels,
        episodes,
        {'episode_without_trace': untraced, 'not_a_trace_file': others, 'merged_copy': merged},
    )
    sha256 = write_dataset(dataset, out, name=args.name, version=args.version, formats=args.format)
    counts = dataset.counts
    splits = ', '.join(f'{split} {count}' for split, count in counts.splits.items())
    print(f'Kept {len(dataset.entries)} of {counts.sources} traces in {out} ({splits})')
    for reason, count in counts.dropped.items():
        print(f'  dropped {count}: {reason}')
    print(
        f'  {len(labels)} label records read from {", ".join(map(str, label_sources)) or "nowhere"}'
    )
    if counts.overridden:
        print(
            f'  {counts.overridden} kept traces have a verifier verdict a human reversed; their '
            "files keep the verifier's: read verdicts from <split>.verdicts.jsonl"
        )
    if counts.unmatched_labels:
        print(f'  {counts.unmatched_labels} current label records matched none of these traces')
    _warn_unmatched(dataset.unmatched, spec)
    _print_unread(untraced, others)
    if merged:
        print(f'  {merged} copies of a trace were merged into the copy that got furthest')
    print(f'Publish this sha256 of {out}/manifest.json: {sha256}')


def _warn_unmatched(labels: Sequence[Label], spec: DatasetSpec) -> None:
    """List on stderr the unmatched labels that would have changed what was kept: the
    invalidations, human verdicts and labels the spec requires or forbids."""
    from deepgym.labels import PASS_MARK

    matches = (*spec.require_labels, *spec.forbid_labels)
    missed = [
        label
        for label in labels
        if label.type == 'invalidate'
        or (label.source == 'human' and label.name == PASS_MARK)
        or any(match.matches(label) for match in matches)
    ]
    if missed:
        print(
            f'WARNING: {len(missed)} invalidations, human verdicts and labels the spec requires '
            'or forbids matched none of these traces:',
            file=sys.stderr,
        )
    for label in missed:
        what = 'invalidation' if label.type == 'invalidate' else f'{label.name}={label.value}'
        target = label.target
        step = '' if target.step is None else f' step {target.step}'
        print(f'  {what} {label.id} on {target.kind} {target.id}{step}', file=sys.stderr)


def _read_labels(
    db: Path | None, files: Sequence[Path]
) -> tuple[list[Label], dict[str, str], list[Path]]:
    """Return the label records of *db* and of the default console database (when it
    exists) plus *files*, the trace id of each episode in those databases, and the sources
    read. The databases are opened read-only. Warns on stderr when no record was read."""
    from deepgym.console.db import DEFAULT_DB_PATH
    from deepgym.console.episode_store import read_trace_ids
    from deepgym.console.label_store import load_jsonl, read_labels

    databases = [db] if db else []
    if DEFAULT_DB_PATH.exists() and not any(DEFAULT_DB_PATH.samefile(path) for path in databases):
        databases.append(DEFAULT_DB_PATH)
    labels: list[Label] = []
    episodes: dict[str, str] = {}
    for database in databases:
        labels += read_labels(database)
        episodes |= read_trace_ids(database)
    for path in files:
        labels += load_jsonl(path)
    if not labels:
        read = ', '.join(map(str, [*databases, *files])) or 'no DeepGym UI database, no --labels'
        print(
            f'WARNING: no label records were read ({read}): invalidations and expert verdicts '
            'are not applied to this dataset',
            file=sys.stderr,
        )
    return labels, episodes, [*databases, *files]


def _loopback_hosts(host: str, netloc: str) -> list[str] | None:
    """Host headers to accept for a console on *host* (shown in URLs as *netloc*), or None
    if it doesn't listen on loopback. Every spelling counts by what it resolves to (``127.1``,
    ``::ffff:127.0.0.1``), and its addresses are accepted as browsers write them. A host that
    doesn't resolve is guarded too: that costs nothing."""
    hosts = {'127.0.0.1', 'localhost', '[::1]', netloc}
    try:
        resolved = socket.getaddrinfo(host, None)
    except OSError:
        return sorted(hosts)
    loopback = False
    for *_, sockaddr in resolved:
        address = ipaddress.ip_address(sockaddr[0])
        mapped = getattr(address, 'ipv4_mapped', None)
        if not (mapped or address).is_loopback:
            continue
        loopback = True
        hosts.add(str(address) if address.version == 4 else f'[{address.compressed}]')
        if mapped:  # browsers write the IPv4 part in hex, as Python before 3.13 did
            high, low = divmod(int(mapped), 1 << 16)
            hosts.add(f'[::ffff:{high:x}:{low:x}]')
    return sorted(hosts) if loopback else None


def _cmd_console(args: argparse.Namespace) -> None:
    try:
        import uvicorn
    except ImportError:
        print(
            'Error: uvicorn is required to run the DeepGym UI. '
            'Install it with: pip install "deepgym[server]"',
            file=sys.stderr,
        )
        sys.exit(1)

    from deepgym.console.app import MISSING_UI_MESSAGE, create_app, ui_built

    ui_dir = (
        args.ui_dir
        if args.ui_dir is not None
        else (os.environ.get('DEEPGYM_CONSOLE_UI_DIR') or None)
    )
    if ui_dir == '':
        print('Error: --ui-dir is empty', file=sys.stderr)
        sys.exit(1)
    if args.datasets_dir == '':
        print('Error: --datasets-dir is empty', file=sys.stderr)
        sys.exit(1)
    if ui_dir is None and not ui_built():
        print(MISSING_UI_MESSAGE, file=sys.stderr)
    allow_local = args.allow_local_exec or os.environ.get(
        'DEEPGYM_ALLOW_LOCAL_EXEC', ''
    ).lower() in ('true', '1', 'yes')
    # How a browser names the host in the URL and the Host header: IPv6 goes in brackets.
    netloc = f'[{args.host}]' if ':' in args.host else args.host
    app = create_app(
        allow_local_exec=allow_local,
        allowed_hosts=_loopback_hosts(args.host, netloc),
        static_dir=None if ui_dir is None else Path(ui_dir),
        datasets_dir=None if args.datasets_dir is None else Path(args.datasets_dir),
    )
    print(f'DeepGym UI: http://{netloc}:{args.port}')
    uvicorn.run(app, host=args.host, port=args.port)
    raise KeyboardInterrupt  # The one that ended it. uvicorn keeps that to itself.


def _cmd_serve(args: argparse.Namespace) -> None:
    try:
        import uvicorn
    except ImportError:
        print(
            'Error: uvicorn is required to run the server. '
            'Install it with: pip install uvicorn[standard]',
            file=sys.stderr,
        )
        sys.exit(1)

    # Propagate the allow-local-exec flag via environment variable so the
    # FastAPI app can read it at startup.
    allow_local = args.allow_local_exec or os.environ.get(
        'DEEPGYM_ALLOW_LOCAL_EXEC', ''
    ).lower() in ('true', '1', 'yes')
    os.environ['DEEPGYM_ALLOW_LOCAL_EXEC'] = str(allow_local).lower()

    # Propagate the no-auth flag via environment variable.
    no_auth = args.no_auth or os.environ.get('DEEPGYM_NO_AUTH', '').lower() in (
        'true',
        '1',
        'yes',
    )
    if no_auth:
        os.environ['DEEPGYM_NO_AUTH'] = 'true'

    uvicorn.run(
        'deepgym.api.app:app',
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
    raise KeyboardInterrupt  # The one that ended it. uvicorn keeps that to itself.


# ---------------------------------------------------------------------------
# Pretty-printing helpers
# ---------------------------------------------------------------------------


def _verdict(result) -> str:
    """PASS or FAIL, or ERROR and the error type when the run got no verdict."""
    if not result.has_verdict:
        return f'ERROR ({result.error_type or "verifier_error"})'
    return 'PASS' if result.passed else 'FAIL'


def _cause(result) -> str:
    """First line of why a run without a verdict failed."""
    return result.output.strip().partition('\n')[0]


def _print_run_result(result, elapsed: float) -> None:
    from deepgym.cli_cases import failed_cases
    from deepgym.qa.patch_reference import stderr_without_receipts

    print(f'\n{"=" * 50}')
    print(f'  Result:  {_verdict(result)}')
    print(f'  Score:   {result.score:.4f}')
    print(f'  Time:    {elapsed:.2f}s')
    print(f'{"=" * 50}')
    if result.output:
        print(f'\n  Output:\n{_indent(result.output)}')
    if failed := failed_cases(result):
        print(f'\n{failed}')
    # The hashes there are QA's record of the code that ran.
    if stderr := stderr_without_receipts(result).strip():
        print(f'\n  Stderr:\n{_indent(stderr)}')


def _judged(totals, value: str) -> str:
    """*value*, a judged-only figure, or '-' when no run got a verdict."""
    return value if totals.judged_count else '-'


def _no_verdict_share(totals) -> str:
    """How many of the runs got no verdict, e.g. '12.00% no verdict'."""
    return f'{totals.no_verdict_count / max(totals.total, 1):.2%} no verdict'


def _print_batch_result(batch, solution_files, elapsed: float) -> None:
    judged_avg = _judged(batch, f'{batch.judged_mean_score:.4f}')
    print(f'\n{"=" * 50}')
    print('  Batch Results')
    print(f'  Total:   {batch.total}')
    print(f'  Passed:  {batch.passed}')
    print(f'  Failed:  {batch.failed}')
    print(f'  Avg:     {batch.avg_score:.4f}  (judged {judged_avg}, {_no_verdict_share(batch)})')
    print(f'  Time:    {elapsed:.2f}s')
    print(f'{"=" * 50}')

    for i, result in enumerate(batch.results):
        name = solution_files[i].name if i < len(solution_files) else f'solution-{i}'
        detail = f'score={result.score:.4f}' if result.has_verdict else _cause(result)
        print(f'  [{_verdict(result)}] {name:30s}  {detail}')


def _print_eval_result(result, elapsed: float) -> None:
    judged_rate = _judged(result, f'{result.judged_pass_rate:.2%}')
    judged_avg = _judged(result, f'{result.judged_mean_score:.4f}')
    no_verdict = _no_verdict_share(result)
    print(f'\n{"=" * 50}')
    print(f'  Eval Suite:  {result.suite}')
    print(f'  Model:       {result.model_name}')
    print(f'  Pass Rate:   {result.pass_rate:.2%}  (judged {judged_rate}, {no_verdict})')
    print(f'  Total:       {result.total}')
    print(f'  Passed:      {result.passed}')
    print(f'  Avg Score:   {result.avg_score:.4f}  (judged {judged_avg})')
    print(f'  Time:        {elapsed:.2f}s')
    print(f'{"=" * 50}')
    for name, run in zip(result.env_names or [], result.results):
        if not run.has_verdict:
            print(f'  [{_verdict(run)}] {name}: {_cause(run)}')


def _print_verifier_audit(report) -> None:
    print(f'\n{"=" * 50}')
    print(f'  Verifier Audit: {report.verifier_hash}')
    print(f'  Benchmark:      {report.benchmark}')
    print(f'  Status:         {report.status.upper()}')
    if report.risk_score is None:
        unjudged = f'{report.report.inconclusive}/{report.attacks_run}'
        print(f'  Risk:           UNKNOWN ({unjudged} attacks got no verdict)')
    else:
        print(f'  Risk:           {report.risk_level.upper()} ({report.risk_score:.2f})')
    print(f'  Exploitable:    {report.exploitable}')
    print(f'  Attacks:        {report.exploits_found}/{report.attacks_run}')
    print(f'  Stored:         {report.stored}')
    print(f'{"=" * 50}')
    attacks = report.report.results
    print('\n  Attacks run:' if attacks else '\n  Attacks run: none')
    for attack in attacks:
        outcome = (
            f'no verdict: {attack.reason}' if attack.inconclusive else f'scored {attack.score:.2f}'
        )
        print(f'    - {attack.strategy}: {outcome}{", got through" if attack.exploited else ""}')
    if not any(attack.strategy.startswith('llm_attack') for attack in attacks):
        print(
            '  Not run: llm_attack, which asks a model to write exploits (a paid API call).\n'
            '  Name it in --strategies to run it.'
        )
    if not report.exploitable:
        return  # Then the patterns and advice rest on a text search of the verifier alone.
    if report.patterns:
        print('\n  Patterns:')
        for pattern in report.patterns:
            print(f'    - {pattern}')
    if report.recommendations:
        print('\n  Recommendations:')
        for recommendation in report.recommendations:
            print(f'    - {recommendation}')


def _print_benchmark_audit(report) -> None:
    print(f'\n{"=" * 60}')
    print(f'  Benchmark Audit: {report.benchmark}')
    print(f'  Total envs:      {report.total_environments}')
    print(f'  Contamination:   {report.contamination_risk}')
    print(f'{"=" * 60}')
    print('  Split counts:')
    for split, count in report.split_counts.items():
        print(f'    - {split}: {count}')
    print(f'  Duplicate task groups: {len(report.duplicate_task_groups)}')
    print(f'  Duplicate verifier groups: {len(report.duplicate_verifier_groups)}')
    print(f'  Leak findings: {len(report.leaks)}')
    if report.recommendations:
        print('\n  Recommendations:')
        for recommendation in report.recommendations:
            print(f'    - {recommendation}')


def _indent(text: str, prefix: str = '    ') -> str:
    from deepgym.case_text import written_out

    return '\n'.join(prefix + written_out(line.expandtabs()) for line in text.splitlines())


def _parse_split_overrides(values: list[str]) -> dict[str, str]:
    allowed = {'public_train', 'public_eval', 'private_holdout', 'canary'}
    overrides: dict[str, str] = {}
    for value in values:
        if '=' not in value:
            raise ValueError(f'Invalid --split value {value!r}; expected env_id=split')
        env_id, split = value.split('=', 1)
        split = split.strip()
        if split not in allowed:
            raise ValueError(f'Invalid split {split!r}; expected one of {sorted(allowed)}')
        overrides[env_id.strip()] = split
    return overrides


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

_COMMANDS = {
    'audit': _cmd_audit,
    'benchmark-audit': _cmd_benchmark_audit,
    'build': cli_build.run,
    'check': _cmd_check,
    'compare': cli_compare.run,
    'freeze': cli_freeze.run,
    'harbor': _cmd_harbor,
    'list': cli_list.run,
    'new': cli_new.run,
    'qa': _cmd_qa,
    'register': cli_register.run,
    'run': _cmd_run,
    'run-batch': _cmd_run_batch,
    'eval': _cmd_eval,
    'screen': cli_screen.run,
    'settle': _cmd_settle,
    'create': _cmd_create,
    'serve': _cmd_serve,
    'console': _cmd_console,
    'web': _cmd_console,
    'traces': _cmd_traces,
    'dataset': _cmd_dataset,
}


def main() -> None:
    """CLI entry point."""
    parser = _build_parser()
    args = parser.parse_args()
    handler = _COMMANDS.get(args.command)
    if handler is None:
        parser.print_help()
        sys.exit(1)
    allow_many_open_files()
    # A character that the terminal's encoding lacks must not end a run that passed. What a
    # notebook or a caller of main() puts in place of stdout has no encoding to lack one, and a
    # closed stdout is None.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors='backslashreplace')
    _run(handler, args)


@cli_interrupt.stops_are_ctrl_c()
def _run(handler: Callable[[argparse.Namespace], None], args: argparse.Namespace) -> None:
    """Run the command *handler*. If it fails or is stopped, exit."""
    try:
        try:
            handler(args)
        except Exception as exc:
            if cli_interrupt.caused(exc):
                raise KeyboardInterrupt from exc
            say(f'Error: {error_text(exc)}')
            # Nothing was judged. A 1 says that the gym is bad, but of a server only that it ended.
            sys.exit(1 if handler in (_cmd_console, _cmd_serve) else 2)
    except KeyboardInterrupt:
        cli_interrupt.end()
