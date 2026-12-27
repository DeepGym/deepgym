"""What stands behind a hunk is its line, or text around the diff, or in doubt: then the patch is
refused."""

import re

import pytest

from deepgym.solution_runtime import apply_patch
from tests.patch_hunk_support import FILES, file_header, fixed_files, hunk_at, refused


@pytest.mark.parametrize('counts', [(3, 3), (2, 2), (4, 4), (9, 9)], ids='-{0[0]}+{0[1]}'.format)
def test_the_next_files_git_lines_end_a_hunk(counts: tuple[int, int]) -> None:
    git = 'diff --git a/g b/g\nindex 1111111..2222222 100644\n'
    patch = file_header('f') + hunk_at(3, counts) + git + file_header('g') + hunk_at(7, name='g')

    assert apply_patch(patch, FILES) == fixed_files(f=(3,), g=(7,))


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
        '\nThe hunk\n{header}\n ...\n-f 3\n+f 3 fixed\nis the fix.\n',
        '\n@@name is what Ruby writes.\n',
    ],
)
def test_text_behind_the_diff_stays_text(text: str, counts: tuple[int, int]) -> None:
    hunk = hunk_at(3, counts)
    patch = file_header('f') + hunk + text.format(header=hunk.partition('\n')[0], hunk=hunk)

    assert apply_patch(patch, FILES) == fixed_files(f=(3,))


@pytest.mark.parametrize('counts', [(3, 3), (2, 2)], ids='-{0[0]}+{0[1]}'.format)
@pytest.mark.parametrize('text', ['\n    return b\n', '    Indented text.\n', '- Fixed line 3\n'])
def test_text_that_looks_like_context_stays_text(text: str, counts: tuple[int, int]) -> None:
    assert apply_patch(file_header('f') + hunk_at(3, counts) + text, FILES) == fixed_files(f=(3,))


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
    patch = file_header('f') + hunk_at(3, counts) + text

    if whole:
        assert apply_patch(patch, FILES) == fixed_files(f=(3,))
    else:
        with pytest.raises(ValueError, match='hunk does not match line'):
            apply_patch(patch, FILES)


@pytest.mark.parametrize(
    ('counts', 'lines'),
    [('1,3 +1,3', '- * item\n+ * thing\n'), ('1,3 +1,2', '- item\n'), ('1,2 +1,3', '+ thing\n')],
)
def test_no_changed_line_that_the_header_counts_is_text(counts: str, lines: str) -> None:
    patch = f'{file_header("f")}@@ -{counts} @@\n-a\n+A\n\n{lines}'

    with pytest.raises(ValueError, match='hunk does not match line'):
        apply_patch(patch, {'f': 'a\nb\nc\n' if lines[0] == '+' else 'a\n\nb\n'})


@pytest.mark.parametrize('line', ['----', '-- '])
def test_no_other_line_that_the_header_counts_is_dropped(line: str) -> None:
    patch = f'{file_header("f")}@@ -1,3 +1,2 @@\n-a\n+A\n b\n{line}\n'

    with pytest.raises(ValueError, match='hunk does not match line 3'):
        apply_patch(patch, {'f': 'a\nb\nc\n'})


@pytest.mark.parametrize('behind', ['\n', '\nThis fixes it.\n', ' \n\n', '\n```\n'])
@pytest.mark.parametrize('high', [1, 2])
def test_a_count_that_takes_in_blank_lines_behind_the_hunk_is_only_too_high(
    high: int, behind: str
) -> None:
    counts = (3 + high, 3 + high)
    patch = file_header('f') + hunk_at(3, counts) + '\n' + hunk_at(12, counts) + behind

    assert apply_patch(patch, FILES) == fixed_files(f=(3, 12))


def test_blank_lines_are_left_out_behind_a_removed_line_that_looks_like_a_list_too() -> None:
    patch = f'{file_header("f")}@@ -1,4 +1,3 @@\n-a\n+A\n\n- item\n\n'

    assert apply_patch(patch, {'f': 'a\n\n item\nb\n'}) == {'f': 'A\n\nb\n'}


def test_without_such_a_blank_line_a_hunk_goes_where_its_header_says_or_to_the_only_place() -> None:
    patch = f'{file_header("f")}@@ -{{}},3 +1,3 @@\n-a\n+A\n b\n\n'

    assert apply_patch(patch.format(3), {'f': 'a\nb\n' * 3}) == {'f': 'a\nb\nA\nb\na\nb\n'}
    assert apply_patch(patch.format(1), {'f': 'b\na\na\nb\n'}) == {'f': 'b\na\nA\nb\n'}
    with pytest.raises(ValueError, match='hunk does not match line 2'):
        apply_patch(patch.format(2), {'f': 'a\nb\n' * 3})


@pytest.mark.parametrize('counts', ['1,1 +1,1', '1,2 +1,2', '1,3 +1,3', '1,7 +1,7'])
def test_a_line_that_looks_like_a_list_is_a_change_if_the_file_has_it(counts: str) -> None:
    patch = f'{file_header("f")}@@ -{counts} @@\n-a\n+A\n\n- * item\n+ * thing\n'

    assert apply_patch(patch, {'f': 'a\n\n * item\n'}) == {'f': 'A\n\n * thing\n'}


def test_an_added_line_that_can_be_text_is_refused_where_the_counts_do_not_tell() -> None:
    files = {'f': 'a\nb\n\nc\n'}
    *told, untold = (
        f'{file_header("f")}@@ -1,{n} +1,{n} @@\n-a\n+A\n b\n\n+ item\n' for n in (1, 2, 3, 6)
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
    assert apply_patch(file_header('f') + hunk, {'f': 'a\nb\n\nc'}) == {'f': after}


def test_a_list_behind_a_change_that_the_header_does_not_count_stays_text() -> None:
    patch = f'{file_header("f")}@@ -1,2 +1,1 @@\n a\n-b\n+B\n\n- Fixed b\n'

    assert apply_patch(patch, {'f': 'a\nb\nc\n'}) == {'f': 'a\nB\nc\n'}


@pytest.mark.parametrize('blank', ['', '\n'], ids=['at once', 'behind a blank line'])
@pytest.mark.parametrize('heading', ['--- in short ---', '-----END-----', '-- end --'])
def test_a_heading_in_dashes_behind_the_diff_is_text(heading: str, blank: str) -> None:
    patch = (
        f'{file_header("f")}@@ -1,2 +1,2 @@\n-a\n+A\n b\n{blank}{heading}\n- The title is right.\n'
    )

    assert apply_patch(patch, {'f': 'a\nb\nc\n'}) == {'f': 'A\nb\nc\n'}


@pytest.mark.parametrize('behind', ['', '\n- Fixed the table\n', '\n+ Fixed it\n', '---\nBye\n'])
def test_a_line_of_a_table_is_removed_also_with_text_behind_it(behind: str) -> None:
    """The header does not count it, and it looks like a heading, but the file has it."""
    patch = f'{file_header("f")}@@ -1 +1 @@\n-Name | Value\n+Name\n----- | -----\n{behind}'

    assert apply_patch(patch, {'f': 'Name | Value\n---- | -----\na\n'}) == {'f': 'Name\na\n'}


@pytest.mark.parametrize('counts', ['1,2 +1,2', '1 +1', '1,4 +1,4'])
@pytest.mark.parametrize('new', ['', '+---- | ----- | -----\n'], ids=['removed', 'changed'])
def test_a_line_of_a_table_is_no_heading(new: str, counts: str) -> None:
    """With its sign, the removed one has as many dashes at its end as in front."""
    hunk = f'@@ -{counts} @@\n-Name | Value\n+Name | Value | Notes\n----- | -----\n{new}'

    assert apply_patch(file_header('f') + hunk, {'f': 'Name | Value\n---- | -----\n'}) == {
        'f': f'Name | Value | Notes\n{new[1:]}'
    }


def test_a_removed_banner_that_the_file_lacks_is_no_heading() -> None:
    patch = f'{file_header("f")}@@ -1 +1 @@\n-a\n+A\n--- Users --\n'

    assert 'does not match' in refused(patch, {'f': 'a\nb\n'})


@pytest.mark.parametrize(
    ('lines', 'file'),
    [
        ('- b\n+ B\n--- END ---\n', 'a\n b\n'),
        ('---\n--- END ---\n', 'a\n--\n'),
        ('--- END ---\n-b\n', 'a\nb\n'),
    ],
    ids=['list', 'rule', 'change behind it'],
)
def test_no_line_beside_a_heading_is_left_out(lines: str, file: str) -> None:
    """The header does not count them, and those in front can be text as well."""
    patch = f'{file_header("f")}@@ -1 +1 @@\n a\n{lines}'

    assert refused(patch, {'f': file}).endswith('but its header counts 1 and 1')
