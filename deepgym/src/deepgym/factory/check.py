"""``deepgym check``: a fast authoring loop over one environment folder.

Static checks first (files, metadata schema, verifier source); if they hold, the
reference runs twice, an empty and a stub solution run once (a multi-turn folder
replays its reference actions and an agent that quits at once), and the runs'
protocol output is checked. Last, an existing approval.json is checked against the
files. Hack attacks and mutants are left to ``deepgym qa``.

:func:`lint_env` adds advisory warnings about the judge code (see
:mod:`deepgym.verifier_lint`) and about a task that shows its own answer; they never
change the result.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import ValidationError

from deepgym.computer_use import desktop_requirement
from deepgym.factory.approval import approval_check
from deepgym.json_reading import read_json
from deepgym.models import (
    REFERENCE_ACTIONS,
    REFERENCE_FILES,
    EnvMetadata,
    MultiTurnEnvironment,
)
from deepgym.qa.checks import episode_results, run_verdicts
from deepgym.qa.outage import QAClient
from deepgym.qa.protocol import answer_protocol_check, protocol_check
from deepgym.qa.reach import wrong_place
from deepgym.qa.report import QACheck
from deepgym.qa.single_turn import single_turn_checks_with_results
from deepgym.registry import load_environment_dir, read_support_files, support_file_paths
from deepgym.text_reading import read_text
from deepgym.verifier_lint import lint_verifier
from deepgym.verifier_template import detect_verifier_mode

if TYPE_CHECKING:
    from deepgym.core import DeepGym

_RERUNS = 1
"""One extra reference run: enough to catch nondeterminism while authoring."""


def check_env(env_dir: Path, dg: DeepGym | QAClient) -> list[QACheck]:
    """Run every authoring check on the environment folder *env_dir*.

    Args:
        env_dir: The folder, as ``deepgym new`` lays it out.
        dg: Client whose backend runs the verifier. A QAClient of the caller's tells it
            afterwards whether the sandbox provider works.

    Returns:
        files, metadata and verifier_source; then, if those pass, reference_passes,
        deterministic, empty_fails, stub_fails (single-turn), reference_execution and
        unchanged_fails where they apply, and protocol; then approval.
        A desktop env on an unsupported backend reports a single inconclusive
        reference_passes instead of the run checks: nothing here can replay it.
    """
    if (env_dir / 'task.toml').is_file():
        return [_harbor_check(env_dir), approval_check(env_dir)]
    if (env_dir / 'test_patch.diff').is_file():
        details = (
            'image-based repo task (test_patch.diff): it runs only in its image; '
            'deepgym check covers verifier.py folders such as deepgym new --kind repo-patch'
        )
        return [QACheck(name='files', status='skip', details=details), approval_check(env_dir)]
    try:
        checks = static_checks(env_dir)
    except OSError as exc:
        return [QACheck(name='files', status='fail', details=f'a file cannot be read: {exc}')]
    if all(check.status == 'pass' for check in checks):
        client = dg if isinstance(dg, QAClient) else QAClient(dg)
        checks += client.told(_run_checks(env_dir, client))
    return [*checks, approval_check(env_dir)]


def static_checks(env_dir: Path) -> list[QACheck]:
    """The checks of a verifier.py folder that run nothing: files, metadata, verifier_source."""
    metadata, metadata_check = _metadata_check(env_dir)
    return [_files_check(env_dir, metadata), metadata_check, _verifier_check(env_dir)]


def _harbor_check(env_dir: Path) -> QACheck:
    """Load a Harbor task folder (task.toml) through its loader; only ``deepgym check
    --mode e2b`` runs it (see :mod:`deepgym.harbor.task_check`)."""
    try:
        load_environment_dir(env_dir)
    except (ValueError, OSError) as exc:
        return QACheck(name='files', status='fail', details=f'Harbor task does not load: {exc}')
    details = 'Harbor task (task.toml) loads; nothing ran: --mode e2b builds and grades it'
    return QACheck(name='files', status='pass', details=details)


def _metadata_check(env_dir: Path) -> tuple[EnvMetadata | None, QACheck]:
    """Parse metadata.json against :class:`EnvMetadata`."""
    path = env_dir / 'metadata.json'
    if not path.is_file():
        details = 'metadata.json is missing; it needs at least {"name": "<env name>"}'
        return None, QACheck(name='metadata', status='fail', details=details)
    try:
        metadata = EnvMetadata.model_validate(read_json(path.read_text(encoding='utf-8')))
    except ValidationError as exc:
        errors = '; '.join(
            f'{".".join(map(str, error["loc"])) or "metadata"}: {error["msg"]}'
            for error in exc.errors()
        )
        if any(error['type'] == 'extra_forbidden' for error in exc.errors()):
            errors += f' (known keys: {", ".join(EnvMetadata.model_fields)})'
        return None, QACheck(name='metadata', status='fail', details=f'metadata.json: {errors}')
    except (OSError, ValueError) as exc:
        wrong = 'cannot be read' if isinstance(exc, OSError) else 'is not valid JSON'
        return None, QACheck(
            name='metadata', status='fail', details=f'metadata.json {wrong}: {exc}'
        )
    details = f'{metadata.type} env {metadata.name!r}, {_difficulty(metadata)}'
    return metadata, QACheck(name='metadata', status='pass', details=details)


def _difficulty(metadata: EnvMetadata) -> str:
    """What the metadata says of the difficulty, and what measures it: a check does not."""
    if metadata.difficulty == 'unmeasured':
        return 'difficulty unmeasured (deepgym screen measures it)'
    return f'difficulty {metadata.difficulty} (a guess unless deepgym screen measured it)'


def _files_check(env_dir: Path, metadata: EnvMetadata | None) -> QACheck:
    """Check the folder contract: the files every environment needs."""
    problems = []
    task, references = env_dir / 'task.md', [env_dir / name for name in REFERENCE_FILES]
    try:
        if not task.is_file() or not read_text(task).strip():
            problems.append('task.md is missing or empty (it is the prompt the model sees)')
        for reference in filter(Path.is_file, references):
            read_text(reference)
    except ValueError as exc:
        problems.append(str(exc))
    if not (env_dir / 'verifier.py').is_file():
        problems.append('verifier.py is missing (it scores every solution)')
    # A metadata.json that cannot be read names no type, but an episode in the folder tells it.
    episode = (
        metadata.type in ('multi-turn', 'computer-use')
        if metadata
        else (env_dir / REFERENCE_ACTIONS).is_file()
    )
    if episode:
        if not (env_dir / REFERENCE_ACTIONS).is_file():
            problems.append(f'{REFERENCE_ACTIONS} is missing (the episode that must score 1.0)')
    elif not any(map(Path.is_file, references)):
        problems.append(f'{" or ".join(REFERENCE_FILES)} is missing (it must score 1.0)')
    if metadata:
        try:
            read_support_files(env_dir, metadata.support_files)
        except (OSError, ValueError) as exc:
            problems.append(str(exc))
    if problems:
        return QACheck(name='files', status='fail', details='; '.join(problems))
    return QACheck(name='files', status='pass', details='task, verifier, reference and metadata')


def _verifier_check(env_dir: Path) -> QACheck:
    """Parse verifier.py and name its shape. Says nothing about isolation (see lint_env)."""
    path = env_dir / 'verifier.py'
    if not path.is_file():
        return QACheck(name='verifier_source', status='skip', details='no verifier.py')
    try:
        source = read_text(path)
        ast.parse(source)
    except SyntaxError as exc:
        details = f'verifier.py:{exc.lineno}: {exc.msg}'
        return QACheck(name='verifier_source', status='fail', details=details)
    except ValueError as exc:
        return QACheck(name='verifier_source', status='fail', details=str(exc))
    details = f'{detect_verifier_mode(source)} verifier'
    return QACheck(name='verifier_source', status='pass', details=details)


def lint_env(env_dir: Path) -> list[str]:
    """Advisory warnings about *env_dir*: its judge code, and a task that shows its answer.

    The judge code is verifier.py and its support. Never a check: findings don't change
    ``deepgym check``'s result, and an empty list proves nothing about isolation (see
    :mod:`deepgym.verifier_lint`).
    """
    path = env_dir / 'verifier.py'
    if not path.is_file():
        return []
    metadata, _ = _metadata_check(env_dir)
    support = {}
    try:
        listed = support_file_paths(env_dir, metadata.support_files if metadata else [])
    except (OSError, ValueError):  # a name that no file can have: the load check says so
        listed = []
    for _, rel in listed:
        try:
            support[rel] = (env_dir / rel).read_text(encoding='utf-8')
        except (OSError, UnicodeDecodeError):  # missing or not text: the files check says so
            continue
    prepended = metadata is not None and metadata.type in ('multi-turn', 'computer-use')
    try:
        warnings = lint_verifier(read_text(path), support, prepended=prepended)
    except SyntaxError as exc:
        warnings = [f'{exc.filename}:{exc.lineno}: {exc.msg}; the lint could not read it']
    except (OSError, ValueError) as exc:
        warnings = [f'{exc}; the lint could not read it']
    return [*warnings, *_answer_in_task(env_dir)]


def _answer_in_task(env_dir: Path) -> list[str]:
    """Warn when task.md holds every line the reference solution writes.

    For a diff those are the lines it adds and does not also remove: a line it only moves
    or indents again was in the starting files, so a task that shows those files shows it.
    For a Python file they are its code without docstrings and comment lines. Indentation
    is ignored, so the pasted diff, the fixed file and the solution itself all count. A
    task that shows only some of the lines gets no warning, and the comparison is of text:
    an answer given in other words is not noticed.
    """
    task = env_dir / 'task.md'
    reference = next((env_dir / f for f in REFERENCE_FILES if (env_dir / f).is_file()), None)
    if reference is None or not task.is_file():
        return []
    try:
        source, prompt = read_text(reference), read_text(task)
    except (OSError, ValueError):  # the files check says so
        return []
    if reference.suffix == '.diff':
        changes = [line for line in source.splitlines() if line[:3] not in ('+++', '---')]
        removed = {line[1:].strip() for line in changes if line.startswith('-')}
        lines = [
            line[1:] for line in changes if line.startswith('+') and line[1:].strip() not in removed
        ]
    else:
        lines = _code_lines(source)
    written = {line.strip() for line in lines} - {''}
    if not written or not all(line in prompt for line in written):
        return []
    verb = 'adds' if reference.suffix == '.diff' else 'holds'
    return [
        f'task.md: shows every line {reference.name} {verb} ({len(written)}), '
        'so the prompt gives the answer away'
    ]


def _code_lines(source: str) -> list[str]:
    """*source*'s lines without docstrings and comment lines; every line if it doesn't parse."""
    lines = source.splitlines()
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return lines
    documented = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
    prose = {
        number
        for node in ast.walk(tree)
        if isinstance(node, documented) and ast.get_docstring(node, clean=False) is not None
        for number in range(node.body[0].lineno, node.body[0].end_lineno + 1)
    }
    return [
        line
        for number, line in enumerate(lines, start=1)
        if number not in prose and not line.lstrip().startswith('#')
    ]


def _run_checks(env_dir: Path, dg: DeepGym) -> list[QACheck]:
    """Run the reference, empty and stub solutions (or episodes) and judge them.

    A desktop env on an unsupported backend reports a single inconclusive
    ``reference_passes``: no local session can drive a desktop, so there is no evidence.
    """
    try:
        env = load_environment_dir(env_dir)
    except (ValueError, OSError) as exc:
        return [QACheck(name='load', status='fail', details=str(exc))]
    runs = 1 + _RERUNS
    if isinstance(env, MultiTurnEnvironment):
        try:
            ast.parse(env.final_verifier_code)
        except SyntaxError as exc:
            details = f'verifier.py with its support files prepended: line {exc.lineno}: {exc.msg}'
            return [QACheck(name='load', status='fail', details=details)]
        if flags := desktop_requirement(env, dg.backend):
            details = f'a computer-use env needs a desktop: run with {flags}'
            return [QACheck(name='reference_passes', status='inconclusive', details=details)]
        results = episode_results(env, env.reference_actions or [], dg, _RERUNS)
        return [*run_verdicts(results, runs), protocol_check(results)]
    checks, results = single_turn_checks_with_results(env, env.reference_solution, dg, _RERUNS)
    if wrong_place(checks):
        return checks
    return [*checks, answer_protocol_check(env, checks, results)]
