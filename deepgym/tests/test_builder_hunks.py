"""Hunk controls represent the reference's actual edits against the pristine files."""

from pathlib import Path

import pytest

from deepgym.factory.builder_gate import gate_build
from deepgym.factory.patch_controls import isolated_hunk_controls
from deepgym.factory.scaffold import scaffold
from deepgym.solution_runtime import apply_patch

_CONTROLS = Path('controls/must_fail')


@pytest.mark.parametrize(('score', 'status'), [(0.5, 'pass'), (1.0, 'fail')])
@pytest.mark.usefixtures('confined_patch_grading')
def test_builder_requires_partial_hunks_to_score_below_full(
    tmp_path: Path, score: float, status: str
) -> None:
    gym = scaffold('amounts', 'repo-patch', tmp_path)
    note = tmp_path / 'SOURCE.md'
    note.write_text('Hunk regression test using the bundled repo-patch task.')
    (gym / 'reference_solution.diff').write_text(
        '--- a/amounts.py\n+++ b/amounts.py\n'
        '@@ -1,0 +2,2 @@\n+\n+from decimal import Decimal\n'
        "@@ -6 +8 @@\n-    return int(float(amount.replace(',', '')) * 100)\n"
        "+    return int(Decimal(amount.replace(',', '')) * 100)\n"
    )
    # The Decimal call alone fails every case: nothing imports Decimal.
    with (gym / 'verifier.py').open('a') as verifier:
        verifier.write(
            '\ngrade_cases = verify\n'
            'def verify(solution_path, test_cases_path=None):\n'
            '    patch = solution_source(solution_path)\n'
            '    result = grade_cases(solution_path, test_cases_path)\n'
            "    call_only = '+    return int(Decimal(' in patch\n"
            "    if call_only and '+from decimal import Decimal' not in patch "
            "and not result['passed']:\n"
            f'        result.update(score={score!r}, passed={score!r} == 1.0)\n'
            '    return result\n'
        )
    report = gate_build(gym, 'local', note)
    assert (gym / _CONTROLS / 'deepgym_hunk_1').is_file()
    assert (gym / _CONTROLS / 'deepgym_hunk_2').is_file()
    assert report.status == status, [(c.name, c.details) for c in report.checks if not c.passed]
    if status == 'fail':
        controls = next(c for c in report.checks if c.name == 'controls')
        assert 'must_fail/deepgym_hunk_2: 4 of 4 runs wrong' in controls.details


def test_multifile_hunks_apply_independently_to_the_original_files() -> None:
    files = {'a': 'A\nkeep\n-- before\nmiddle\nZ', 'b': 'two\u2028parts\r\n'}
    reference = (
        'diff --git a/a b/a\n--- a/a\n+++ b/a\n@@ -1,2 +1,4 @@ add rows\n A\n'
        '+extra 1\n+extra 2\n keep\n'
        '@@ -3,3 +5,3 @@ change tail\n--- before\n+++ after\n middle\n'
        '-Z\n\\ No newline at end of file\n+Z!\n\\ No newline at end of file\n'
        'diff --git a/b b/b\n--- a/b\n+++ b/b\n@@ -1 +1 @@\n-two\u2028parts\n+updated\n'
    )
    controls = isolated_hunk_controls(reference, files)
    assert list(controls) == [_CONTROLS / f'deepgym_hunk_{n}' for n in (1, 2, 3)]
    first, second, third = controls.values()
    assert apply_patch(first, files) == {
        **files,
        'a': 'A\nextra 1\nextra 2\nkeep\n-- before\nmiddle\nZ',
    }
    assert '@@ -3,3 +3,3 @@ change tail' in second
    assert apply_patch(second, files) == {**files, 'a': 'A\nkeep\n++ after\nmiddle\nZ!'}
    assert apply_patch(third, files) == {**files, 'b': 'updated\r\n'}


def test_isolated_deletion_uses_a_zero_length_target_range_before_the_old_line() -> None:
    files = {'lines': 'one\ntwo\nthree\nfour\n'}
    reference = (
        '--- a/lines\n+++ b/lines\n@@ -1,0 +2,2 @@\n+extra a\n+extra b\n@@ -3 +4,0 @@\n-three\n'
    )
    insert, delete = isolated_hunk_controls(reference, files).values()
    assert '@@ -1,0 +2,2 @@' in insert
    assert '@@ -3,1 +2,0 @@' in delete
    assert apply_patch(delete, files) == {'lines': 'one\ntwo\nfour\n'}


def test_later_section_for_the_same_file_uses_pristine_coordinates() -> None:
    files = {'lines': 'one\ntwo\n'}
    header = '--- a/lines\n+++ b/lines\n'
    reference = header + '@@ -0,0 +1 @@\n+extra\n' + header + '@@ -3 +3 @@\n-two\n+TWO\n'
    _, second = isolated_hunk_controls(reference, files).values()
    assert '@@ -2,1 +2,1 @@' in second
    assert apply_patch(second, files) == {'lines': 'one\nTWO\n'}

    dependent = header + '@@ -0,0 +1 @@\n+extra\n' + header + '@@ -1 +1 @@\n-extra\n+MORE\n'
    assert apply_patch(dependent, files) == {'lines': 'MORE\none\ntwo\n'}
    with pytest.raises(ValueError, match='depends on an earlier edit'):
        isolated_hunk_controls(dependent, files)


@pytest.mark.parametrize('noop', ['', '@@ -3 +3 @@\n-tail\n+tail\n'])
def test_single_complete_edit_is_never_a_must_fail_control(noop: str) -> None:
    files = {'a': 'old\nuntouched\ntail\n'}
    reference = '--- a/a\n+++ b/a\n@@ -1 +1 @@\n-old\n+new\n' + noop
    assert apply_patch(reference, files) != files
    assert isolated_hunk_controls(reference, files) == {}


def test_stock_patch_separates_the_import_from_the_decimal_call(tmp_path: Path) -> None:
    gym = scaffold('patch', 'repo-patch', tmp_path)
    original = (gym / 'repo/amounts.py').read_text()
    files = {'amounts.py': original}
    reference = (gym / 'reference_solution.diff').read_text()
    controls = isolated_hunk_controls(reference, files)
    assert list(controls) == [
        _CONTROLS / 'deepgym_hunk_1_edit_1',
        _CONTROLS / 'deepgym_hunk_1_edit_2',
    ]
    imports, call = controls.values()
    import_only = original.replace('\n\n\n', '\n\nfrom decimal import Decimal\n\n\n', 1)
    assert apply_patch(imports, files) == {'amounts.py': import_only}
    assert apply_patch(call, files) == {'amounts.py': original.replace('float(', 'Decimal(')}
    fixed = import_only.replace('float(', 'Decimal(')
    assert apply_patch(reference, files) == {'amounts.py': fixed}


def test_single_hunk_partial_edits_keep_crlf_and_final_newline_markers() -> None:
    files = {'a': 'first\r\nspacer\r\nlast'}
    reference = (
        '--- a/a\n+++ b/a\n@@ -1,3 +1,4 @@\n first\n+extra\n spacer\n'
        '-last\n\\ No newline at end of file\n+LAST\n\\ No newline at end of file\n'
    )
    insert, replace = isolated_hunk_controls(reference, files).values()
    assert apply_patch(insert, files) == {'a': 'first\r\nextra\r\nspacer\r\nlast'}
    assert apply_patch(replace, files) == {'a': 'first\r\nspacer\r\nLAST'}
