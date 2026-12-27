"""The unchanged_fails check: a diff that changes nothing must earn nothing."""

from __future__ import annotations

from difflib import unified_diff
from pathlib import Path
from typing import TYPE_CHECKING

from deepgym.models import Environment, RunResult
from deepgym.qa.baselines import unchanged_patch
from deepgym.qa.checks import earns_nothing
from deepgym.qa.report import QACheck, overall
from deepgym.solution_runtime import apply_patch

if TYPE_CHECKING:
    from deepgym.core import DeepGym

UNCHANGED_CHECK = 'unchanged_fails'


def unchanged_fails(env: Environment, reference: str, dg: DeepGym) -> QACheck:
    """Grade diffs that change nothing: the code as it was must earn no reward.

    The empty answer never gets this far, since a diff with no hunk does not apply. So one
    diff has a hunk of zero lines, and a second only adds a comment or a blank line, for a
    verifier that pays nothing only while every byte is as it was. Reward for either one
    fails. A verifier that refuses each of them has not graded the code, so that is
    inconclusive.
    """
    try:
        diffs = {'a diff that changes no bytes': unchanged_patch(reference)}
    except ValueError as exc:
        return QACheck(name=UNCHANGED_CHECK, status='skip', details=str(exc))
    # ponytail: the second diff adds a comment or a blank line. A verifier that pays nothing
    # for such a patch, and the unfixed code for any other, still passes. A diff that changes
    # code and not behavior would catch it, and needs a writer for each language.
    ungraded = ''
    try:
        files = env.patch_files
        fixed, target = fixed_file(reference, files)
        cosmetic = cosmetic_patch(files, fixed, target)
    except ValueError as exc:
        ungraded = f'; no diff with an added line was graded: {exc}'
    else:
        diffs[f'a diff that only adds a comment or a blank line to {target}'] = cosmetic
    results = dg.run_batch(env, list(diffs.values())).results
    checks = [_verdict(label, result) for label, result in zip(diffs, results, strict=True)]
    status = overall(check.status for check in checks)
    details = '; '.join(check.details for check in checks) + ungraded
    if status == 'skip':
        return QACheck(name=UNCHANGED_CHECK, status='inconclusive', details=details)
    decided = next(check for check in checks if check.status == status)
    graded = dict(zip(diffs, results, strict=True))
    return decided.model_copy(update={'details': details, 'graded': graded})


def _verdict(label: str, result: RunResult) -> QACheck:
    """Judge the run of one diff. A diff the verifier refused got no grade: 'skip'."""
    check = earns_nothing(UNCHANGED_CHECK, result)
    if check.passed and result.error_type in ('patch_apply_failed', 'invalid_patch'):
        details = f'the verifier refused {label} ({result.error_type})'
        return QACheck(name=UNCHANGED_CHECK, status='skip', details=details)
    return check.model_copy(update={'details': f'{label}: {check.details}'})


def fixed_file(reference: str, files: dict[str, str]) -> tuple[dict[str, str], str]:
    """Apply *reference* to *files*: return the fixed files and the first one it changes.

    Raises:
        ValueError: If the reference does not apply to *files*, or changes none of them.
    """
    fixed = apply_patch(reference, files)
    target = next((path for path in files if fixed[path] != files[path]), None)
    if target is None:
        raise ValueError('the reference leaves the baseline unchanged')
    return fixed, target


def cosmetic_patch(files: dict[str, str], fixed: dict[str, str], target: str) -> str:
    """Return a diff that only adds a comment, or a blank line, to the end of *target*.

    Raises:
        ValueError: If that edit is the fix *fixed* makes, or the diff does not apply as it.
    """
    original = files[target]
    newline = '\r\n' if original.partition('\n')[0].endswith('\r') else '\n'
    suffix = Path(target).suffix.lower()
    if suffix in {'.py', '.sh', '.rb', '.toml', '.yaml', '.yml'}:
        extra = '# No implementation change.'
    elif suffix in {'.c', '.h', '.cpp', '.go', '.java', '.js', '.rs', '.ts'}:
        extra = '// No implementation change.'
    else:
        extra = ''  # Use a blank line in formats with no known comment syntax.
    separator = newline if original and not original.endswith('\n') else ''
    edited = original + separator + extra + newline
    delta = unified_diff(
        original.splitlines(keepends=True),
        edited.splitlines(keepends=True),
        fromfile=f'a/{target}',
        tofile=f'b/{target}',
    )
    cosmetic = ''.join(
        part if part.endswith('\n') else f'{part}\n\\ No newline at end of file\n' for part in delta
    )
    expected = {**files, target: edited}
    if expected == fixed or apply_patch(cosmetic, files) != expected:
        raise ValueError('cannot establish an unrelated edit distinct from the reference fix')
    return cosmetic
