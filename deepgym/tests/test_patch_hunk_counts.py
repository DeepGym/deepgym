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

_FILES = {name: ''.join(f'{name} {n}\n' for n in range(1, 21)) for name in 'fg'}
_HEADER = re.compile(r'(?m)^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@')


def _head(name: str) -> str:
    return f'--- a/{name}\n+++ b/{name}\n'


def _hunk(line: int, counts: tuple[int, int] = (3, 3), name: str = 'f') -> str:
    """A hunk that changes *line* of *name* between two others, so (3, 3) are the right counts."""
    return (
        f'@@ -{line - 1},{counts[0]} +{line - 1},{counts[1]} @@\n'
        f' {name} {line - 1}\n-{name} {line}\n+{name} {line} fixed\n {name} {line + 1}\n'
    )


def _fixed(**lines: tuple[int, ...]) -> dict[str, str]:
    """The files after hunks for these *lines* of each."""
    files = dict(_FILES)
    for name, numbers in lines.items():
        for n in numbers:
            files[name] = files[name].replace(f'{name} {n}\n', f'{name} {n} fixed\n')
    return files


@pytest.mark.parametrize('place', [0, 1, 2])
@pytest.mark.parametrize(
    'counts',
    [(2, 2), (1, 1), (0, 0), (4, 4), (5, 5), (9, 9), (3, 2), (3, 4), (2, 3), (4, 3)],
    ids='-{0[0]}+{0[1]}'.format,
)
def test_a_hunk_with_wrong_counts_keeps_all_its_lines(counts: tuple[int, int], place: int) -> None:
    given = [(3, 3)] * 3
    given[place] = counts
    first, second = _hunk(3, given[0]), _hunk(12, given[1])
    patch = _head('f') + first + second + _head('g') + _hunk(7, given[2], 'g')

    assert apply_patch(patch, _FILES) == _fixed(f=(3, 12), g=(7,))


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
    patch = _head('f') + _hunk(3) + line + '\n' + _hunk(12)

    fixed = _fixed(f=(3, 12))

    assert apply_patch(patch, _FILES) == {**fixed, 'f': fixed['f'].replace('f 4\nf 5\n', after)}


def test_blank_lines_before_and_between_hunks_change_nothing() -> None:
    patch = (
        _head('f') + '\n' + _hunk(3) + '\n \n' + _hunk(12) + '\n' + _head('g') + _hunk(7, name='g')
    )

    assert apply_patch(patch, _FILES) == _fixed(f=(3, 12), g=(7,))


@pytest.mark.parametrize('counts', ['1,1 +1,1', '1,3 +1,3', '1,8 +1,8'])
def test_a_hunk_goes_on_behind_blank_context_whose_space_is_missing(counts: str) -> None:
    patch = f'{_head("f")}@@ -{counts} @@\n a\n\n-b\n+B\n\n-c\n'

    assert apply_patch(patch, {'f': 'a\n\nb\n\nc\n'}) == {'f': 'a\n\nB\n\n'}


@pytest.mark.parametrize('added', [1, 3, 7])
def test_an_empty_file_is_filled_whatever_the_header_counts(added: int) -> None:
    patch = f'{_head("f")}@@ -0,0 +1,{added} @@\n+x = 1\n+\n+y = 2\n\n'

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
            _head('f') + _hunk(3) + 'and\n' + _hunk(12),
            f"the hunk '@@ -11,3 +11,3 @@' {_NO_FILE}",
        ),
        (_hunk(3) + _head('f') + _hunk(12), f"the hunk '@@ -2,3 +2,3 @@' {_NO_FILE}"),
        (
            _head('f') + _hunk(3) + 'and\n' + _hunk(12).replace(' f 11', 'f 11'),
            f"the hunk '@@ -11,3 +11,3 @@' {_NO_FILE}",
        ),
        (
            _head('f') + _hunk(3) + 'and\n' + _hunk(12).replace('-11,3 +11,3', '-2,3 +2,3'),
            f"the hunk '@@ -2,3 +2,3 @@' {_NO_FILE}",
        ),
        (
            _head('f') + _hunk(3) + '+++ b/g\n' + _hunk(7, name='g'),
            f"the hunk '@@ -6,3 +6,3 @@' {_NO_FILE}",
        ),
        (
            _head('f') + _hunk(3) + _hunk(12).replace('-11,3 +11,3', '...'),
            "f: malformed hunk header '@@ ... @@'",
        ),
        (
            _head('f') + _hunk(3).replace('+f 3', 'oops\n+f 3'),
            "f: hunk 1 (@@ -2,3 +2,3 @@): 'oops' has no space, + or - in front",
        ),
        (
            _head('f') + _hunk(3, (2, 2)) + 'f 5\n+new\n',
            "f: hunk 1 (@@ -2,2 +2,2 @@): 'f 5' has no space, + or - in front",
        ),
        (
            _head('f') + _hunk(3) + _hunk(12, (4, 4)) + 'f 14\n',
            "f: hunk 2 (@@ -11,4 +11,4 @@): 'f 14' has no space, + or - in front",
        ),
        (
            _head('f') + _hunk(3) + '-f 6\n',
            'f: hunk does not match line 5; hunk 1 (@@ -2,3 +2,3 @@) has 4 old and 3 new lines, '
            'but its header counts 3 and 3',
        ),
        (
            _head('f') + '@@ -5,2 +5,3 @@\n+new\n',
            'f: hunk only adds lines, and its header does not say after which line; '
            'hunk 1 (@@ -5,2 +5,3 @@) has 0 old and 1 new lines, but its header counts 2 and 3',
        ),
        (
            _head('f') + '@@ -5,2 +5,3 @@\n\n' + _hunk(12),
            'f: hunk 1 (@@ -5,2 +5,3 @@) has 0 old and 0 new lines, but its header counts 2 and 3',
        ),
    ],
)
def test_a_patch_that_would_lose_a_part_is_refused(patch: str, message: str) -> None:
    with pytest.raises(ValueError) as refused:
        apply_patch(patch, _FILES)

    assert str(refused.value) == message


@pytest.mark.parametrize(
    ('counts', 'lines'),
    [('1,3 +1,3', '- * item\n+ * thing\n'), ('1,3 +1,2', '- item\n'), ('1,2 +1,3', '+ thing\n')],
)
def test_no_changed_line_that_the_header_counts_is_text(counts: str, lines: str) -> None:
    patch = f'{_head("f")}@@ -{counts} @@\n-a\n+A\n\n{lines}'

    with pytest.raises(ValueError, match='hunk does not match line'):
        apply_patch(patch, {'f': 'a\nb\nc\n' if lines[0] == '+' else 'a\n\nb\n'})


@pytest.mark.parametrize('line', ['----', '-- '])
def test_no_other_line_that_the_header_counts_is_dropped(line: str) -> None:
    patch = f'{_head("f")}@@ -1,3 +1,2 @@\n-a\n+A\n b\n{line}\n'

    with pytest.raises(ValueError, match='hunk does not match line 3'):
        apply_patch(patch, {'f': 'a\nb\nc\n'})


@pytest.mark.parametrize('behind', ['\n', '\nThis fixes it.\n', ' \n\n', '\n```\n'])
@pytest.mark.parametrize('high', [1, 2])
def test_a_count_that_takes_in_blank_lines_behind_the_hunk_is_only_too_high(
    high: int, behind: str
) -> None:
    counts = (3 + high, 3 + high)
    patch = _head('f') + _hunk(3, counts) + '\n' + _hunk(12, counts) + behind

    assert apply_patch(patch, _FILES) == _fixed(f=(3, 12))


def test_without_such_a_blank_line_a_hunk_goes_where_its_header_says_or_to_the_only_place() -> None:
    patch = f'{_head("f")}@@ -{{}},3 +1,3 @@\n-a\n+A\n b\n\n'

    assert apply_patch(patch.format(3), {'f': 'a\nb\n' * 3}) == {'f': 'a\nb\nA\nb\na\nb\n'}
    assert apply_patch(patch.format(1), {'f': 'b\na\na\nb\n'}) == {'f': 'b\na\nA\nb\n'}
    with pytest.raises(ValueError, match='hunk does not match line 2'):
        apply_patch(patch.format(2), {'f': 'a\nb\n' * 3})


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
        patch = '\n'.join([_head('f') + header, *rows, rng.choice(['', '\nDone.', '```'])])
        with pytest.raises(ValueError, match='hunk does not match line'):
            apply_patch(patch, {'f': ''.join(f'{line}\n' for line in before)})


@pytest.mark.parametrize('counts', [(3, 3), (2, 2), (4, 4), (9, 9)], ids='-{0[0]}+{0[1]}'.format)
def test_the_next_files_git_lines_end_a_hunk(counts: tuple[int, int]) -> None:
    git = 'diff --git a/g b/g\nindex 1111111..2222222 100644\n'
    patch = _head('f') + _hunk(3, counts) + git + _head('g') + _hunk(7, name='g')

    assert apply_patch(patch, _FILES) == _fixed(f=(3,), g=(7,))


@pytest.mark.parametrize('counts', ['1,1 +1,1', '1,2 +1,2', '1,3 +1,3', '1,7 +1,7'])
def test_a_line_that_looks_like_a_list_is_a_change_if_the_file_has_it(counts: str) -> None:
    patch = f'{_head("f")}@@ -{counts} @@\n-a\n+A\n\n- * item\n+ * thing\n'

    assert apply_patch(patch, {'f': 'a\n\n * item\n'}) == {'f': 'A\n\n * thing\n'}


def test_an_added_line_that_can_be_text_is_refused_where_the_counts_do_not_tell() -> None:
    files = {'f': 'a\nb\n\nc\n'}
    *told, untold = (
        f'{_head("f")}@@ -1,{n} +1,{n} @@\n-a\n+A\n b\n\n+ item\n' for n in (1, 2, 3, 6)
    )

    assert [apply_patch(patch, files) for patch in told] == [{'f': 'A\nb\n\nc\n'}] * 3
    with pytest.raises(ValueError, match=re.escape("'+ item' can be one of its lines or text")):
        apply_patch(untold, files)


_NO_NEWLINE = '\\ No newline at end of file\n'


@pytest.mark.parametrize(
    ('hunk', 'after'),
    [
        ('@@ -1,2 +1,2 @@\n-a\n+A\n b\n+ * new\n', 'A\nb\n * new\n\nc'),
        ('@@ -1,2 +1,2 @@\n-a\n+A\n b\n\n+ * new\n', 'A\nb\n\nc'),
        (f'@@ -3,1 +3,1 @@\n \n-c\n{_NO_NEWLINE}+C\n{_NO_NEWLINE}', 'a\nb\n\nC'),
    ],
    ids=['a comment goes on', 'a list behind a blank line', 'no newline at the end'],
)
def test_what_stands_behind_the_counted_lines_is_the_hunks_or_text(hunk: str, after: str) -> None:
    assert apply_patch(_head('f') + hunk, {'f': 'a\nb\n\nc'}) == {'f': after}


def test_a_list_behind_a_change_that_the_header_does_not_count_stays_text() -> None:
    patch = f'{_head("f")}@@ -1,2 +1,1 @@\n a\n-b\n+B\n\n- Fixed b\n'

    assert apply_patch(patch, {'f': 'a\nb\nc\n'}) == {'f': 'a\nB\nc\n'}


@pytest.mark.parametrize('counts', [(3, 3), (2, 2)], ids='-{0[0]}+{0[1]}'.format)
@pytest.mark.parametrize(
    'text',
    [
        '\nThis fixes it.\n',
        '\n- Fixed line 3\n- Kept the rest\n',
        '+ Fixed line 3\n',
        '\n+ Fixed line 3\n+ Kept the rest\n',
        '\n---\nThat is all.\n',
        '-- \n2.39.1\n',
        ' \n\n',
        '```\n\n- Fixed line 3, which was\n\n-    wrong\n',
        '\nThe hunk\n{header}\nis the fix.\n',
        '\nThe hunk\n{hunk}is the fix.\n',
        '\nThe hunk\n{hunk}\n- fixes line 3\n',
        '\n@@name is what Ruby writes.\n',
    ],
)
def test_text_behind_the_diff_stays_text(text: str, counts: tuple[int, int]) -> None:
    hunk = _hunk(3, counts)
    patch = _head('f') + hunk + text.format(header=hunk.partition('\n')[0], hunk=hunk)

    assert apply_patch(patch, _FILES) == _fixed(f=(3,))


@pytest.mark.parametrize(
    ('counts', 'text', 'whole'),
    [
        ((6, 6), '\nThis fixes it.\n', True),
        ((4, 4), '```\n\n- Fixed line 3\n', True),
        ((4, 4), '\nThis fixes it.\n', True),
        ((4, 4), '\n+ Fixed line 3\n', True),
        ((4, 4), '\n- Fixed line 3\n', True),
        ((6, 6), '\n- Fixed line 3\n- Kept the rest\n', False),
        ((6, 6), '\n---\nThat is all.\n', False),
        ((4, 4), '-- \n2.39.1\n', False),
    ],
)
def test_text_that_a_header_counts_is_no_text(
    counts: tuple[int, int], text: str, whole: bool
) -> None:
    patch = _head('f') + _hunk(3, counts) + text

    if whole:
        assert apply_patch(patch, _FILES) == _fixed(f=(3,))
    else:
        with pytest.raises(ValueError, match='hunk does not match line'):
            apply_patch(patch, _FILES)


@pytest.mark.parametrize('counts', [(3, 3), (2, 2)], ids='-{0[0]}+{0[1]}'.format)
@pytest.mark.parametrize('text', ['\n    return b\n', '    Indented text.\n', '- Fixed line 3\n'])
def test_text_that_looks_like_context_stays_text(text: str, counts: tuple[int, int]) -> None:
    assert apply_patch(_head('f') + _hunk(3, counts) + text, _FILES) == _fixed(f=(3,))


def _judged(patch: str) -> RunResult:
    """The run of a judge that wants lines 3 and 12 of f fixed."""
    verifier = (
        'from deepgym_solution import apply_patch, solution_source\n\n\n'
        'def verify(solution_path, test_cases_path=None):\n'
        '    try:\n'
        f'        files = apply_patch(solution_source(solution_path), {_FILES!r})\n'
        '    except ValueError as exc:\n'
        "        return {'score': 0.0, 'passed': False, 'details': str(exc)}\n"
        f'    right = files == {_fixed(f=(3, 12))!r}\n'
        "    return {'score': float(right), 'passed': right, 'details': 'graded'}\n"
    )
    return DeepGym(mode='local').run(Environment(task='t', verifier_code=verifier), patch)


def test_the_result_names_a_hunk_that_was_read_by_its_lines() -> None:
    right, wrong = (_judged(_head('f') + _hunk(3, n) + _hunk(12, n)) for n in ((3, 3), (2, 2)))

    assert (right.passed, wrong.passed) == (True, True)
    assert 'Hunks read by' not in right.stderr
    assert (
        'Hunks read by their lines, as their header counts wrong: 2. The first: f: hunk 1 '
        '(@@ -2,2 +2,2 @@) has 3 old and 3 new lines, but its header counts 2 and 2.'
    ) in wrong.stderr


def test_the_result_says_why_a_patch_was_refused() -> None:
    result = _judged(_head('f') + _hunk(3, (2, 2)) + '-f 6\n' + _hunk(12))

    assert (result.passed, result.score) == (False, 0.0)
    assert result.output == (
        'f: hunk does not match line 5; hunk 1 (@@ -2,2 +2,2 @@) has 4 old and 3 new lines, '
        'but its header counts 2 and 2'
    )


@pytest.mark.parametrize('off', [-2, -1, 1, 2])
def test_qa_reads_a_reference_with_wrong_counts_as_the_judge_does(off: int) -> None:
    files = {'m.py': 'def f(x):\n    y = x\n    return y\n\n\ndef g(x):\n    z = x\n    return z\n'}
    right = _head('m.py') + (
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
