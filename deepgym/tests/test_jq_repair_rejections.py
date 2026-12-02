"""Exhaustive rejection witnesses must compare native jq streams on intact records."""

import runpy
from pathlib import Path

import pytest

verify_indistinguishable = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / 'scripts/jq_repair_rejections.py')
)['verify_indistinguishable']


def test_rejection_checks_every_subset_and_preserves_retained_ancestors() -> None:
    source = '{"tag":"keep","groups":[{"rows":[1,2],"batch":0},{"rows":[3],"batch":1}]}'
    paths = [['groups', i, 'rows', j] for i, j in ((0, 0), (0, 1), (1, 0))]
    reference = '.groups[] | .batch, .rows[]'
    guarded = (
        'if .tag == "keep" and all(.groups[]; (.rows|length) > 0) '
        f'then ({reference}) else error("damaged envelope") end'
    )
    assert verify_indistinguishable(reference, guarded, source, paths) == 6


@pytest.mark.parametrize(
    'mutant',
    [
        'if . == [true,3] then reverse[] else .[] end',
        '.[] | if . == true then 1 else . end',
        'if . == [true,3] then empty else .[] end',
        'if . == [true,3] then error("failed") else .[] end',
    ],
)
def test_rejection_fails_on_order_type_length_or_execution(mutant: str) -> None:
    with pytest.raises(ValueError, match='rejection witness failed'):
        verify_indistinguishable('.[]', mutant, '[true,2,3]', [[0], [1], [2]])


def test_all_40_ordered_projections_must_be_covered_by_the_witnesses() -> None:
    paths = [[i] for i in range(4)]
    assert (
        verify_indistinguishable(
            'first', ['max', '.[:-1] | first'], '[1,2,3,4]', paths, reorder=True
        )
        == 40
    )


def test_reordering_can_separate_filters_that_agree_in_source_order() -> None:
    source = '{"rows":[1,2,3],"id":1}'
    paths = [['rows', i] for i in range(3)]
    assert verify_indistinguishable('.rows[0]', '.rows|min', source, paths) == 6
    with pytest.raises(ValueError, match='no matching witness for projection'):
        verify_indistinguishable('.rows[0]', '.rows|min', source, paths, reorder=True)
