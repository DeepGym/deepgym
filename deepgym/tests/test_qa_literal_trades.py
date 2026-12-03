"""A literal dict or list in code trades its values by the rule the values of a data file do."""

import pytest

from deepgym.qa.mutants import mutants

_BOTH_WAYS = (
    'redistribute dict values 1 and 2 (+1, -1)',
    'redistribute dict values 1 and 2 (-1, +1)',
)


def _trades(literal: str) -> dict[str, str]:
    """What each trade between two values of *literal* is called, and what it leaves."""
    found = mutants(f'def f():\n    return {literal}\n')
    return {
        mutant.description.removeprefix('line 2: '): mutant.source.split('return ')[1].rstrip()
        for mutant in found
        if mutant.description.startswith(('line 2: swap', 'line 2: redistribute'))
    }


@pytest.mark.parametrize(
    ('literal', 'swapped', 'one_more', 'one_less'),
    [
        ("{'A': 7, 'B': 11}", "{'A': 11, 'B': 7}", "{'A': 8, 'B': 10}", "{'A': 6, 'B': 12}"),
        # A float stays a float however it is written, so the type gives no change away.
        (
            "{'a': 1e3, 'b': 2.}",
            "{'a': 2., 'b': 1e3}",
            "{'a': 1001.0, 'b': 1.0}",
            "{'a': 999.0, 'b': 3.0}",
        ),
        # The sum is exact in decimal: as floats, 0.1 less one and one more is not 0.1.
        (
            "{'a': 0.1, 'b': 0.2}",
            "{'a': 0.2, 'b': 0.1}",
            "{'a': 1.1, 'b': -0.8}",
            "{'a': -0.9, 'b': 1.2}",
        ),
        # Equal numbers have nothing to swap, whatever their type.
        ("{'a': 1, 'b': 1.0}", None, "{'a': 2, 'b': 0.0}", "{'a': 0, 'b': 2.0}"),
        # A number that is not written in decimal digits swaps and no more.
        ("{'a': 0x10, 'b': 2}", "{'a': 2, 'b': 0x10}", None, None),
        ("{'a': 1j, 'b': 2}", "{'a': 2, 'b': 1j}", None, None),
        # A float holds about 16 digits. One more or less leaves a larger one as it was, and
        # then the code is the reference again, or a change to one value that keeps no total.
        ("{'lo': -1e18, 'hi': 1e18}", "{'lo': 1e18, 'hi': -1e18}", None, None),
        ("{'a': 1e18, 'b': 2.0}", "{'a': 2.0, 'b': 1e18}", None, None),
        # An int is read whole, however long it is.
        (
            "{'a': 100000000000000000000, 'b': 2}",
            "{'a': 2, 'b': 100000000000000000000}",
            "{'a': 100000000000000000001, 'b': 1}",
            "{'a': 99999999999999999999, 'b': 3}",
        ),
    ],
)
def test_two_values_of_a_literal_swap_and_pass_a_unit_each_way(
    literal: str, swapped: str | None, one_more: str | None, one_less: str | None
) -> None:
    names = ('swap dict values 1 and 2', *_BOTH_WAYS)
    wanted = dict(zip(names, (swapped, one_more, one_less), strict=True))

    assert _trades(literal) == {name: left for name, left in wanted.items() if left is not None}
