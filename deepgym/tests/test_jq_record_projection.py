"""The projection can move records but cannot change their source bytes."""

import json
import runpy
from pathlib import Path

import pytest

project_array = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / 'scripts/jq_record_projection.py')
)['project_array']


@pytest.mark.parametrize('envelope', [False, True])
def test_projection_preserves_record_lexemes_and_envelope(envelope: bool) -> None:
    records = ['{\r\n "v" : 1.20e+02\r\n}', r'{"v":"\u00e9"}', '{"v":[",]"]}']
    source = '[ ' + ',\r\n'.join(records) + ' ]'
    parent = []
    if envelope:
        source = '{"meta":{"Services":[0]},"Services":' + source + ',"tail":1.00}\r\n'
        parent = ['Services']
    paths = [[*parent, i] for i in range(len(records))]
    assert project_array(source, paths, [0, 1, 2]) == source
    actual = project_array(source, paths, [2, 0])
    assert actual == source.replace(',\r\n'.join(records), records[2] + ',\r\n' + records[0])
    values = json.loads(actual)
    assert (values['Services'] if envelope else values) == [json.loads(records[i]) for i in (2, 0)]


def test_projection_refuses_overlapping_or_unrelated_records() -> None:
    source = '{"a":[1,2],"b":[3]}'
    with pytest.raises(ValueError, match='every sibling'):
        project_array(source, [['a', 0], ['b', 0]], [0, 1])
    with pytest.raises(ValueError, match='distinct original'):
        project_array(source, [['a', 0], ['a', 1]], [0, 0])
