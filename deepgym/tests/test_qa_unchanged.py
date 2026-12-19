"""A diff that changes nothing must earn nothing, with no byte changed or with one idle line."""

from pathlib import Path

import pytest

from deepgym.core import DeepGym, build_batch_result
from deepgym.factory.scaffold import scaffold
from deepgym.models import RunResult
from deepgym.qa import QAOptions, run_qa
from deepgym.qa.baselines import unchanged_patch
from deepgym.qa.unchanged import cosmetic_patch, fixed_file, unchanged_fails
from deepgym.registry import load_environment_dir
from deepgym.solution_runtime import apply_patch

_ALWAYS_WRONG = (
    '--- a/amounts.py\n+++ b/amounts.py\n@@ -6 +6 @@\n'
    "-    return int(float(amount.replace(',', '')) * 100)\n+    return None\n"
)
# Pay the share of cases passed. The unfixed code already gets most cases right.
PER_CASE = ("'score': 1.0 if solved else 0.0,", "'score': passed / len(cases) if cases else 0.0,")
# Pay nothing for a patch that leaves every byte as it was, and grade any other patch.
_UNLESS_NO_BYTE_CHANGED = (
    '    try:\n        function = getattr(',
    "    if files == fixture():\n        return result([], 'the patch changes nothing')\n"
    '    try:\n        function = getattr(',
)
_COMMENT_ONLY = (
    '--- a/amounts.py\n+++ b/amounts.py\n@@ -1,3 +1,4 @@\n'
    ' """Amount helpers."""\n+# reviewed\n \n \n'
)
_NO_BYTES = 'a diff that changes no bytes'
_ONE_LINE = 'a diff that only adds a comment or a blank line to amounts.py'
_UNFIXED = 'score 0.00 (27/62 cases passed)'
_PAID = 'score 0.44 (27/62 cases passed): earned reward without doing the task'


def _repo_patch(tmp_path: Path, *edits: tuple[str, str]) -> Path:
    """A repo-patch scaffold with each (old, new) of *edits* made in its verifier."""
    env = scaffold('example', 'repo-patch', tmp_path)
    verifier = (env / 'verifier.py').read_text()
    for old, new in edits:
        assert old in verifier
        verifier = verifier.replace(old, new)
    (env / 'verifier.py').write_text(verifier)
    if edits:
        # Wrong on every case: it earns zero and differs from the start, and shows nothing.
        (control,) = (env / 'controls/must_zero').iterdir()
        control.write_text(_ALWAYS_WRONG)
    return env


@pytest.mark.parametrize('partial_credit', [True, False])
def test_a_diff_that_changes_nothing_must_earn_nothing(
    tmp_path: Path, local_dg: DeepGym, partial_credit: bool
) -> None:
    env = _repo_patch(tmp_path, *([PER_CASE] if partial_credit else []))

    report = run_qa(env, local_dg, QAOptions(reruns=1))

    checks = {check.name: check for check in report.checks}
    assert checks['controls'].status == 'pass', checks['controls'].details
    expected, graded = ('fail', _PAID) if partial_credit else ('pass', _UNFIXED)
    assert checks['unchanged_fails'].status == report.status == expected, report.checks
    assert checks['unchanged_fails'].details == f'{_NO_BYTES}: {graded}; {_ONE_LINE}: {graded}'


def test_a_diff_that_only_adds_a_comment_must_earn_nothing(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    env = _repo_patch(tmp_path, PER_CASE, _UNLESS_NO_BYTE_CHANGED)
    assert local_dg.run(load_environment_dir(env), _COMMENT_ONLY).score == 27 / 62

    report = run_qa(env, local_dg, QAOptions(reruns=1))

    checks = {check.name: check for check in report.checks}
    unchanged = checks['unchanged_fails']
    assert unchanged.status == report.status == 'fail', report.checks
    assert unchanged.score == 27 / 62
    assert unchanged.details == (
        f'{_NO_BYTES}: score 0.00 (the patch changes nothing); {_ONE_LINE}: {_PAID}'
    )


def test_a_diff_that_changes_nothing_says_when_it_was_not_graded(
    tmp_path: Path, local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = load_environment_dir(scaffold('example', 'repo-patch', tmp_path))
    reference = env.reference_solution
    only_adds = '--- /dev/null\n+++ b/new.py\n@@ -0,0 +1 @@\n+VALUE = 1\n'

    skipped = unchanged_fails(env, only_adds, local_dg)

    assert (skipped.status, skipped.details) == (
        'skip',
        'reference patch has no hunk for an existing file',
    )

    (graded,) = local_dg.run_batch(env, [unchanged_patch(reference)]).results
    refused = graded.model_copy(update={'error_type': 'patch_apply_failed'})

    def answer(*runs: RunResult) -> tuple[str, str]:
        monkeypatch.setattr(local_dg, 'run_batch', lambda *args: build_batch_result(runs, 0))
        check = unchanged_fails(env, reference, local_dg)
        return check.status, check.details

    # A verifier with a patch tool of its own may refuse a hunk of no lines: a zero, with
    # nothing graded. The diff with context still gets the code as it was graded.
    turned_away = f'the verifier refused {_NO_BYTES} (patch_apply_failed)'
    assert answer(refused, graded) == ('pass', f'{turned_away}; {_ONE_LINE}: {_UNFIXED}')
    invalid = graded.model_copy(update={'error_type': 'invalid_patch'})
    assert answer(refused, invalid) == (
        'inconclusive',
        f'{turned_away}; the verifier refused {_ONE_LINE} (invalid_patch)',
    )

    # Without the file's text QA cannot write the second diff, and the check says so.
    env = env.model_copy(update={'support_files': {}})
    assert answer(graded) == (
        'pass',
        f'{_NO_BYTES}: {_UNFIXED}; no diff with an added line was graded: '
        "patch edits 'amounts.py', which is not one of []",
    )


@pytest.mark.parametrize(
    'source', ['', 'one\n', 'no final newline', 'one\ntwo\nthree\nfour\n', 'one\r\ntwo\r\n']
)
@pytest.mark.parametrize(
    ('name', 'line'),
    [
        ('nested/task.py', '# No implementation change.'),
        ('lib.rs', '// No implementation change.'),
        ('notes.txt', ''),
    ],
)
def test_the_added_line_is_the_only_change_to_the_file(source: str, name: str, line: str) -> None:
    files = {name: source, 'sibling.md': 'untouched'}

    patch = cosmetic_patch(files, {**files, name: 'fixed\n'}, name)

    newline = '\r\n' if '\r\n' in source else '\n'
    ended = source + newline if source == 'no final newline' else source
    assert apply_patch(patch, files) == {**files, name: ended + line + newline}
    if source.endswith('four\n'):
        # Context, as diff -u writes it: a patch tool that needs some takes the hunk.
        hunk = f'@@ -2,3 +2,4 @@\n two\n three\n four\n+{line}\n'
        assert patch == f'--- a/{name}\n+++ b/{name}\n{hunk}'


def test_no_line_is_added_when_that_line_is_the_fix_or_nothing_was_fixed() -> None:
    files = {'notes.txt': 'old\n'}

    with pytest.raises(ValueError, match='distinct from the reference fix'):
        cosmetic_patch(files, {'notes.txt': 'old\n\n'}, 'notes.txt')
    rewrites_the_same = '--- a/notes.txt\n+++ b/notes.txt\n@@ -1 +1 @@\n-old\n+old\n'
    with pytest.raises(ValueError, match='leaves the baseline unchanged'):
        fixed_file(rewrites_the_same, files)
