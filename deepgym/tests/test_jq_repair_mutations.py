"""Check the jq mutation operators independently of the pack's current survivors."""

import json
import runpy
import subprocess
from pathlib import Path

import pytest

mutations = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / 'scripts' / 'jq_repair_mutations.py')
)['mutations']


def _variants(reference: str, source: object) -> dict[str, str]:
    programs = mutations(reference, source)
    # Compile every generated program without executing filters outside their input domain.
    probes = ','.join(f'({program}\n)' for program in programs.values())
    subprocess.run(['jq', '-n', '--', f'empty | ({probes})'], check=True, capture_output=True)
    return programs


def test_each_iteration_site_is_mutated_even_for_singleton_arrays() -> None:
    ref = '.items[].groups[]'
    variants = _variants(ref, {'items': [{'groups': [1]}]})
    assert {
        '.items[0].groups[]',
        '.items[].groups[0]',
        '.items[].groups[-1]',
        '.items[:-1][].groups[]',
    } <= set(variants.values())
    assert 'drop_last_output' in variants


def test_swaps_array_position_and_extrema_on_the_projected_key() -> None:
    variants = _variants('.[0].category', [{'category': None, 'quota': 2, 'enabled': True}])
    assert {
        '.[-1].category',
        '.[].category',
        '(. | max_by(.category)).category',
        '(. | min_by(.category)).category',
        '(. | max_by(.quota)).category',
        '(. | min_by(.quota)).category',
        '(. | min).category',
        '(. | max).category',
        '(. | min_by(-.quota)).category',
        '(. | max_by(-.quota)).category',
        '(.[:-1])[0].category',
    } <= set(variants.values())
    assert not any('(-.enabled)' in program for program in variants.values())
    assert {'first', 'last', 'max_by(.category)'} <= set(
        _variants('min_by(.category)', []).values()
    )
    assert {'last(.[])', '([.[]] | min)', '([.[]] | max)'} <= set(
        _variants('first(.[])', []).values()
    )


def test_truncation_retains_the_original_choice_and_tie_order() -> None:
    source = [{'quota': 2, 'category': value} for value in ('first', 'last')]
    variants = _variants('.[0].category', source)

    def run(program: str, data: list) -> object:
        return json.loads(
            subprocess.check_output(['jq', '-c', '--', program], input=json.dumps(data).encode())
        )

    assert run(variants['truncate_before_selector@0'], source) == 'first'
    assert run(variants['truncate_before_selector@0'], [source[0]]) is None
    assert run(variants['min_negated.quota@0'], source) == 'first'
    assert run(variants['max_negated.quota@0'], source) == 'last'
    for reference in ('first', 'last', 'min', 'max', 'min_by(.quota)', 'max_by(.quota)'):
        assert (
            _variants(reference, source)['truncate_before_selector@0'] == f'(.[:-1] | {reference})'
        )


def test_sort_mutations_use_all_record_keys_and_nested_siblings() -> None:
    first = {'NextBus': {'EstimatedArrival': '10:13', 'Load': 'Seats Available'}}
    second = {'ServiceNo': '141', 'SubsequentBus': {'EstimatedArrival': '10:22'}}
    source = {'Services': [first, second]}
    ref = '.Services |= sort_by(.NextBus.EstimatedArrival)'
    variants = _variants(ref, source)
    assert variants == mutations(ref, source)
    assert ref not in variants.values()
    for other in ('.NextBus.Load', '.SubsequentBus.EstimatedArrival', '.ServiceNo'):
        assert f'.Services |= sort_by({other})' in variants.values()
        assert f'.Services |= sort_by({other}, .NextBus.EstimatedArrival)' in variants.values()
    assert (
        '.Services |= sort_by([.NextBus.EstimatedArrival == null, .NextBus.EstimatedArrival])'
        in variants.values()
    )


def test_mutates_predicates_in_interpolation_but_leaves_literals_and_comments_alone() -> None:
    ref = r'".skip[] select(.) \\(.unchanged[]) \(.items[] | select(.k == "x"))" # .skip[]'
    variants = _variants(ref, {})
    by_key = [p for name, p in variants.items() if name.startswith('drop_predicate@')]
    assert by_key == [ref.replace('select(.k == "x")', '.')]
    indexed = [p for name, p in variants.items() if name.startswith('first@')]
    assert indexed == [ref.replace('.items[]', '.items[0]')]
    assert '(if length > 1 then .[:-1] else . end)' in _variants('map(select(.))', []).values()


def test_recursive_order_is_a_behavioral_mutation() -> None:
    ref = 'walk(if type == "array" then add else . + 1 end)'
    variants = _variants(ref, [1, 2])
    (top_down,) = (
        program for name, program in variants.items() if name.startswith('top_down_walk@')
    )
    outputs = [
        json.loads(subprocess.check_output(['jq', '-c', '--', p], input=b'[1,2]'))
        for p in (ref, top_down)
    ]
    assert outputs == [5, 3]


def test_unrecognized_sort_shape_cannot_silently_skip_wrong_keys() -> None:
    with pytest.raises(ValueError, match='unsupported jq sort'):
        mutations('map(.) | sort_by(if .k then .a else .b end)', [])
    with pytest.raises(ValueError, match='no supported structural mutation site'):
        mutations('length', [])
