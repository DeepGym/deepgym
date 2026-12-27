"""A patch from which a line would be left out is refused, and the error names that line."""

import pytest

from deepgym.solution_runtime import apply_patch

_HEAD = '--- a/f\n+++ b/f\n'
_NO_SIGN = 'has no space, + or - in front'


def _refused(patch: str, files: dict[str, str]) -> str:
    with pytest.raises(ValueError) as refused:
        apply_patch(patch, files)
    return str(refused.value)


@pytest.mark.parametrize('counts', ['1,6 +1,6', '1,2 +1,2', '1,3 +1,3', '1,9 +1,9'])
@pytest.mark.parametrize(
    'line', ['```sh', '```', '~~~', 'diff a b', 'Index: 3', '# Heading', 'class C:']
)
@pytest.mark.parametrize('sign', ['', ' '], ids=['any change', "a list's change"])
def test_a_context_line_that_lost_its_space_does_not_end_the_patch(
    sign: str, line: str, counts: str
) -> None:
    files = {'f': f'top\n\n{line}\n{sign}old\nbelow\nend\n'}
    rows = [f'-{sign}old', f'+{sign}new', ' below', ' end', '']
    right = '\n'.join(['@@ -1,6 +1,6 @@', '-top', '+TOP', ' ', f' {line}', *rows])
    wrong = '\n'.join([f'@@ -{counts} @@', '-top', '+TOP', ' ', line, *rows])

    assert apply_patch(_HEAD + right, files) == {'f': f'TOP\n\n{line}\n{sign}new\nbelow\nend\n'}
    assert _refused(_HEAD + wrong, files) == f'f: hunk 1 (@@ -{counts} @@): {line!r} {_NO_SIGN}'


def test_a_line_that_lost_the_blanks_at_its_end_too_is_the_same_line() -> None:
    patch = f'{_HEAD}@@ -1,3 +1,3 @@\n-top\n+TOP\n```sh\n-old\n+new\n'

    assert _refused(patch, {'f': 'top\n```sh  \nold\n'}).endswith(f"'```sh' {_NO_SIGN}")


@pytest.mark.parametrize(
    ('counts', 'behind'),
    [
        ('1,3 +1,4', '+new\n'),  # The header counts the added line, and nothing follows it.
        ('1,3 +1,4', '+ new\n'),
        ('1,9 +1,9', '+ new\n end\n'),  # The header is no help, but a line with its space is.
        ('1,9 +1,9', ' end\n+new\n'),
        ('1,2 +1,2', ' end\n+ new\n last\n'),
    ],
)
@pytest.mark.parametrize('line', ['# Heading', '```'])
def test_added_lines_alone_are_not_left_out_either(line: str, counts: str, behind: str) -> None:
    patch = f'{_HEAD}@@ -{counts} @@\n-top\n+TOP\n \n{line}\n{behind}'

    assert f'{line!r} {_NO_SIGN}' in _refused(patch, {'f': f'top\n\n{line}\nend\nlast\n'})


@pytest.mark.parametrize('high', [0, 1, 2, 3])
@pytest.mark.parametrize(
    'text',
    [
        '```\n',
        '```\n\nDone.\n',
        '```\n\n+1 keeps it right.\n',
        '```\n\n-1 is no longer returned.\n',
        '```\n\n+ Fixed the title\n- Kept the rest\n',
        '\n```diff\n-x = 1\n+x = 2\n```\n',
    ],
)
def test_a_fence_that_the_file_has_there_too_still_ends_the_diff(text: str, high: int) -> None:
    """The fence around the diff reads like the next line of a file that has one there."""
    patch = f'{_HEAD}@@ -1,{1 + high} +1,{1 + high} @@\n-top\n+TOP\n{text}'

    assert apply_patch(patch, {'f': 'top\n```\n\nend\n'}) == {'f': 'TOP\n```\n\nend\n'}


@pytest.mark.parametrize(
    ('counts', 'text'),
    [('1,3 +1,3', '+1 for the title.\n+ Fixed it\n'), ('1,9 +1,9', '+ Fixed it\nBye\n')],
)
def test_text_stays_text_also_behind_a_line_that_lost_its_space(counts: str, text: str) -> None:
    """Nothing is lost there: the line without its space is only context."""
    patch = f'{_HEAD}@@ -{counts} @@\n-top\n+TOP\n```\n end\n{text}'

    assert apply_patch(patch, {'f': 'top\n```\nend\nlast\n'}) == {'f': 'TOP\n```\nend\nlast\n'}


def test_a_list_in_front_of_the_line_proves_nothing() -> None:
    patch = f'{_HEAD}@@ -1 +1 @@\n-top\n+TOP\n+ Fixed it\n```\n end\n'

    assert apply_patch(patch, {'f': 'top\n```\nend\n'}) == {'f': 'TOP\n```\nend\n'}


def test_a_hunk_header_that_the_file_has_there_too_starts_the_next_hunk() -> None:
    patch = f'{_HEAD}@@ -1 +1 @@\n-top\n+TOP\n@@ -3 +3 @@\n-old\n+new\n'

    assert apply_patch(patch, {'f': 'top\n@@ -3 +3 @@\nold\n'}) == {'f': 'TOP\n@@ -3 +3 @@\nnew\n'}


def test_the_next_files_header_ends_a_hunk_also_if_the_file_has_that_line() -> None:
    files = {'f': 'top\n--- a/g\nend\n', 'g': 'a\n'}
    patch = f'{_HEAD}@@ -1,2 +1,3 @@\n-top\n+TOP\n--- a/g\n+++ b/g\n@@ -1 +1 @@\n-a\n+A\n'

    assert apply_patch(patch, files) == {'f': 'TOP\n--- a/g\nend\n', 'g': 'A\n'}


_LAST = '@@ -4 +4 @@\n-d\n+D\n'
_SECOND_FILE = f'--- a/g\n+++ b/g\n{_LAST}'


@pytest.mark.parametrize(
    ('counts', 'line', 'files'),
    [
        ('1,2 +1,1', '--- note', 'a\nb\nc\nd\n'),  # The file lacks the line.
        ('1,1 +1,1', '--- note', 'a\n-- note\nc\nd\n'),  # The header does not count it.
        ('1,1 +1,1', '+++ note', 'a\nb\nc\nd\n'),
        ('1,2 +1,2', '\n--- note', 'a\n\nc\nd\n'),
        ('1,1 +1,1', '\n--- note', 'a\nb\nc\nd\n'),  # The blank line is no line of the hunk.
    ],
)
def test_a_changed_line_that_looks_like_half_a_file_header_is_not_left_out(
    counts: str, line: str, files: str
) -> None:
    """A second file with the same last hunk doesn't make that hunk a quote."""
    patch = f'{_HEAD}@@ -{counts} @@\n-a\n+A\n{line}\n{_LAST}{_SECOND_FILE}'

    assert _refused(patch, {'f': files, 'g': 'a\nb\nc\nd\n'}) == (
        "the hunk '@@ -4 +4 @@' follows neither a file header nor another hunk"
    )


@pytest.mark.parametrize(
    'above', ['--- a/f\n', '+++ b/f\n', 'As I said:\n--- f, line 4\n', '--- in short ---\n']
)
def test_a_quote_that_starts_with_half_a_file_header_is_still_a_quote(above: str) -> None:
    patch = f'{_HEAD}{_LAST}\n{above}{_LAST}is the fix.\n'

    assert apply_patch(patch, {'f': 'a\nb\nc\nd\n'}) == {'f': 'a\nb\nc\nD\n'}


@pytest.mark.parametrize('blank', ['', '\n'], ids=['at once', 'behind a blank line'])
@pytest.mark.parametrize('heading', ['--- in short ---', '-----END-----', '-- end --'])
def test_a_heading_in_dashes_behind_the_diff_is_text(heading: str, blank: str) -> None:
    patch = f'{_HEAD}@@ -1,2 +1,2 @@\n-a\n+A\n b\n{blank}{heading}\n- The title is right.\n'

    assert apply_patch(patch, {'f': 'a\nb\nc\n'}) == {'f': 'A\nb\nc\n'}


@pytest.mark.parametrize('behind', ['', '\n- Fixed the table\n', '\n+ Fixed it\n', '---\nBye\n'])
def test_a_line_of_a_table_is_removed_also_with_text_behind_it(behind: str) -> None:
    """The header does not count it, and it looks like a heading, but the file has it."""
    patch = f'{_HEAD}@@ -1 +1 @@\n-Name | Value\n+Name\n----- | -----\n{behind}'

    assert apply_patch(patch, {'f': 'Name | Value\n---- | -----\na\n'}) == {'f': 'Name\na\n'}


@pytest.mark.parametrize('counts', ['1,2 +1,2', '1 +1', '1,4 +1,4'])
@pytest.mark.parametrize('new', ['', '+---- | ----- | -----\n'], ids=['removed', 'changed'])
def test_a_line_of_a_table_is_no_heading(new: str, counts: str) -> None:
    """With its sign, the removed one has as many dashes at its end as in front."""
    hunk = f'@@ -{counts} @@\n-Name | Value\n+Name | Value | Notes\n----- | -----\n{new}'

    assert apply_patch(_HEAD + hunk, {'f': 'Name | Value\n---- | -----\n'}) == {
        'f': f'Name | Value | Notes\n{new[1:]}'
    }


def test_a_removed_banner_that_the_file_lacks_is_no_heading() -> None:
    patch = f'{_HEAD}@@ -1 +1 @@\n-a\n+A\n--- Users --\n'

    assert 'does not match' in _refused(patch, {'f': 'a\nb\n'})


@pytest.mark.parametrize(
    ('lines', 'file'), [('- b\n+ B\n', 'a\n b\n'), ('---\n', 'a\n--\n')], ids=['list', 'rule']
)
def test_no_line_in_front_of_a_heading_is_left_out(lines: str, file: str) -> None:
    """The header does not count them, and they can be text as well."""
    patch = f'{_HEAD}@@ -1 +1 @@\n a\n{lines}--- END ---\n'

    assert _refused(patch, {'f': file}).endswith('but its header counts 1 and 1')
