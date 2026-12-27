"""A patch whose hunk headers count their lines wrong is read in full, or refused with a reason."""

import random
import re
from difflib import unified_diff

import pytest

from deepgym.core import DeepGym
from deepgym.factory.patch_controls import isolated_hunk_controls
from deepgym.models import Environment, RunResult
from deepgym.qa.patch_mutants import patch_mutants
from deepgym.solution_runtime import apply_patch
from tests.patch_hunk_support import FILES, file_header, fixed_files, hunk_at

_HEADER = re.compile(r'(?m)^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@')


@pytest.mark.parametrize('place', [0, 1, 2])
@pytest.mark.parametrize(
    'counts',
    [(2, 2), (1, 1), (0, 0), (4, 4), (5, 5), (9, 9), (3, 2), (3, 4), (2, 3), (4, 3)],
    ids='-{0[0]}+{0[1]}'.format,
)
def test_a_hunk_with_wrong_counts_keeps_all_its_lines(counts: tuple[int, int], place: int) -> None:
    given = [(3, 3)] * 3
    given[place] = counts
    first, second = hunk_at(3, given[0]), hunk_at(12, given[1])
    patch = file_header('f') + first + second + file_header('g') + hunk_at(7, given[2], 'g')

    assert apply_patch(patch, FILES) == fixed_files(f=(3, 12), g=(7,))


@pytest.mark.parametrize(
    ('line', 'after'),
    [
        ('+new', 'f 4\nnew\nf 5\n'),
        ('-f 5', 'f 4\n'),
        ('+ * new', 'f 4\n * new\nf 5\n'),
        ('+ new', 'f 4\n new\nf 5\n'),
    ],
)
def test_a_changed_line_that_the_header_does_not_count_is_applied(line: str, after: str) -> None:
    patch = file_header('f') + hunk_at(3) + line + '\n' + hunk_at(12)

    fixed = fixed_files(f=(3, 12))

    assert apply_patch(patch, FILES) == {**fixed, 'f': fixed['f'].replace('f 4\nf 5\n', after)}


@pytest.mark.parametrize(('count', 'behind'), [(3, ''), (2, '\n')], ids=['count', 'blank line'])
def test_a_high_count_or_a_blank_line_alone_does_not_keep_a_hunk_from_the_nearest_place(
    count: int, behind: str
) -> None:
    patch = f'{file_header("f")}@@ -2,{count} +2,{count} @@\n-a\n+A\n b\n{behind}'

    assert apply_patch(patch, {'f': 'a\nb\n' * 3}) == {'f': 'a\nb\nA\nb\na\nb\n'}


def test_blank_lines_before_and_between_hunks_change_nothing() -> None:
    patch = (
        file_header('f')
        + '\n'
        + hunk_at(3)
        + '\n \n'
        + hunk_at(12)
        + '\n'
        + file_header('g')
        + hunk_at(7, name='g')
    )

    assert apply_patch(patch, FILES) == fixed_files(f=(3, 12), g=(7,))


@pytest.mark.parametrize('counts', ['1,1 +1,1', '1,3 +1,3', '1,8 +1,8'])
def test_a_hunk_goes_on_behind_blank_context_whose_space_is_missing(counts: str) -> None:
    patch = f'{file_header("f")}@@ -{counts} @@\n a\n\n-b\n+B\n\n-c\n'

    assert apply_patch(patch, {'f': 'a\n\nb\n\nc\n'}) == {'f': 'a\n\nB\n\n'}


@pytest.mark.parametrize('added', [1, 3, 7])
def test_an_empty_file_is_filled_whatever_the_header_counts(added: int) -> None:
    patch = f'{file_header("f")}@@ -0,0 +1,{added} @@\n+x = 1\n+\n+y = 2\n\n'

    assert apply_patch(patch, {'f': ''}) == {'f': 'x = 1\n\ny = 2\n'}


def test_random_patches_with_wrong_counts_apply_in_full() -> None:
    rng = random.Random(0)

    def miscount(header: re.Match[str]) -> str:
        off = rng.choice([-3, -2, -1, 1, 2, 3])
        old, new = (max(int(count or 1) + off, 0) for count in header.group(2, 4))
        return f'@@ -{header[1]},{old} +{header[3]},{new} @@'

    for _ in range(500):
        before = [f'line {n}\n' for n in range(rng.randrange(2, 40))]
        after = before.copy()
        for _ in range(rng.randrange(1, 5)):
            at = rng.randrange(len(after))
            after[at : at + rng.randrange(2)] = [f'new {rng.random()}\n'] * rng.randrange(3)
            after = after or before.copy()
        patch = ''.join(unified_diff(before, after, 'a/f', 'b/f', n=rng.randrange(1, 4)))
        if patch:
            patched = apply_patch(_HEADER.sub(miscount, patch), {'f': ''.join(before)})
            assert patched == {'f': ''.join(after)}, patch


_NO_FILE = 'follows neither a file header nor another hunk'


@pytest.mark.parametrize(
    ('patch', 'message'),
    [
        (
            file_header('f') + hunk_at(3) + 'and\n' + hunk_at(12),
            f"the hunk '@@ -11,3 +11,3 @@' {_NO_FILE}",
        ),
        (hunk_at(3) + file_header('f') + hunk_at(12), f"the hunk '@@ -2,3 +2,3 @@' {_NO_FILE}"),
        (
            file_header('f') + hunk_at(3) + 'and\n' + hunk_at(12).replace(' f 11', 'f 11'),
            f"the hunk '@@ -11,3 +11,3 @@' {_NO_FILE}",
        ),
        (
            file_header('f')
            + hunk_at(3)
            + 'and\n'
            + hunk_at(12).replace('-11,3 +11,3', '-2,3 +2,3'),
            f"the hunk '@@ -2,3 +2,3 @@' {_NO_FILE}",
        ),
        *(
            (
                file_header('f') + hunk_at(3) + 'and\n' + hunk_at(3).replace(*other),
                f"the hunk '@@ -2,3 +2,3 @@' {_NO_FILE}",
            )
            for other in [('-f 3', '-f 9'), ('+f 3', '+f 9')]
        ),
        (
            file_header('f') + hunk_at(3) + '+++ b/g\n' + hunk_at(7, name='g'),
            f"the hunk '@@ -6,3 +6,3 @@' {_NO_FILE}",
        ),
        (
            file_header('f') + hunk_at(3) + hunk_at(12).replace('-11,3 +11,3', '...'),
            "f: malformed hunk header '@@ ... @@'",
        ),
        (
            file_header('f') + hunk_at(3).replace('+f 3', 'oops\n+f 3'),
            "f: hunk 1 (@@ -2,3 +2,3 @@): 'oops' has no space, + or - in front",
        ),
        (
            file_header('f') + hunk_at(3, (2, 2)) + 'f 5\n+new\n',
            "f: hunk 1 (@@ -2,2 +2,2 @@): 'f 5' has no space, + or - in front",
        ),
        (
            file_header('f') + hunk_at(3) + hunk_at(12, (4, 4)) + 'f 14\n',
            "f: hunk 2 (@@ -11,4 +11,4 @@): 'f 14' has no space, + or - in front",
        ),
        (
            file_header('f') + hunk_at(3) + '-f 6\n',
            'f: hunk does not match line 5; hunk 1 (@@ -2,3 +2,3 @@) has 4 old and 3 new lines, '
            'but its header counts 3 and 3',
        ),
        (
            file_header('f') + '@@ -5,2 +5,3 @@\n+new\n',
            'f: hunk only adds lines, and its header does not say after which line; '
            'hunk 1 (@@ -5,2 +5,3 @@) has 0 old and 1 new lines, but its header counts 2 and 3',
        ),
        (
            file_header('f') + '@@ -5,2 +5,3 @@\n\n' + hunk_at(12),
            'f: hunk 1 (@@ -5,2 +5,3 @@) has 0 old and 0 new lines, but its header counts 2 and 3',
        ),
    ],
)
def test_a_patch_that_would_lose_a_part_is_refused(patch: str, message: str) -> None:
    with pytest.raises(ValueError) as refused:
        apply_patch(patch, FILES)

    assert str(refused.value) == message


def test_random_hunks_with_a_line_that_the_file_lacks_are_refused() -> None:
    rng = random.Random(0)
    lacking = ['- * no', '-- no', '- no', '----', '-- ', '-no', '-', '', ' ', ' no', '  * no']
    for _ in range(500):
        before = [rng.choice(['', ' * text', f'line {n}']) for n in range(rng.randrange(4, 30))]
        at = rng.randrange(len(before))
        rows = [f' {line}' for line in before[max(at - 3, 0) : at]] + [f'-{before[at]}', '+new']
        rows += [f' {line}' for line in before[at + 1 : at + 4]]
        rows.insert(rng.randrange(len(rows) + 1), rng.choice(lacking))
        old, new = ([row for row in rows if row[:1] != sign] for sign in '+-')
        if any(before[n : n + len(old)] == [row[1:] for row in old] for n in range(len(before))):
            continue  # The file has it at another place.
        if not rows[-1].strip():
            continue  # A blank line at the end can stand behind the hunk.
        start = max(at - 3, 0) + 1
        header = f'@@ -{start},{len(old)} +{start},{len(new)} @@'
        patch = '\n'.join([file_header('f') + header, *rows, rng.choice(['', '\nDone.', '```'])])
        with pytest.raises(ValueError, match='hunk does not match line'):
            apply_patch(patch, {'f': ''.join(f'{line}\n' for line in before)})


def _judged(patch: str) -> RunResult:
    """The run of a judge that wants lines 3 and 12 of f fixed."""
    verifier = (
        'from deepgym_solution import apply_patch, solution_source\n\n\n'
        'def verify(solution_path, test_cases_path=None):\n'
        '    try:\n'
        f'        files = apply_patch(solution_source(solution_path), {FILES!r})\n'
        '    except ValueError as exc:\n'
        "        return {'score': 0.0, 'passed': False, 'details': str(exc)}\n"
        f'    right = files == {fixed_files(f=(3, 12))!r}\n'
        "    return {'score': float(right), 'passed': right, 'details': 'graded'}\n"
    )
    return DeepGym(mode='local').run(Environment(task='t', verifier_code=verifier), patch)


def test_the_result_names_a_hunk_that_was_read_by_its_lines() -> None:
    right, wrong = (
        _judged(file_header('f') + hunk_at(3, n) + hunk_at(12, n)) for n in ((3, 3), (2, 2))
    )

    assert (right.passed, wrong.passed) == (True, True)
    assert 'Hunks read by' not in right.stderr
    assert (
        'Hunks read by their lines, as their header counts wrong: 2. The first: f: hunk 1 '
        '(@@ -2,2 +2,2 @@) has 3 old and 3 new lines, but its header counts 2 and 2.'
    ) in wrong.stderr


def test_the_result_says_why_a_patch_was_refused() -> None:
    result = _judged(file_header('f') + hunk_at(3, (2, 2)) + '-f 6\n' + hunk_at(12))

    assert (result.passed, result.score) == (False, 0.0)
    assert result.output == (
        'f: hunk does not match line 5; hunk 1 (@@ -2,2 +2,2 @@) has 4 old and 3 new lines, '
        'but its header counts 2 and 2'
    )


@pytest.mark.parametrize('off', [-2, -1, 1, 2])
def test_qa_reads_a_reference_with_wrong_counts_as_the_judge_does(off: int) -> None:
    files = {'m.py': 'def f(x):\n    y = x\n    return y\n\n\ndef g(x):\n    z = x\n    return z\n'}
    right = file_header('m.py') + (
        '@@ -1,3 +1,3 @@\n def f(x):\n-    y = x\n+    y = x + 1\n     return y\n'
        '@@ -6,3 +6,3 @@\n def g(x):\n-    z = x\n+    z = x - 1\n     return z\n'
    )
    wrong = _HEADER.sub(f'@@ -\\1,{3 + off} +\\3,{3 + off} @@', right)

    broken, partial = (
        [[apply_patch(answer, files) for answer in answers] for answers in readings]
        for readings in (
            [[m.source for m in patch_mutants(patch, files).mutants] for patch in (right, wrong)],
            [isolated_hunk_controls(patch, files).values() for patch in (right, wrong)],
        )
    )

    assert broken[0] and broken[0] == broken[1]
    assert len(partial[0]) == 2 and partial[0] == partial[1]
