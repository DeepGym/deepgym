"""Check rejection witnesses on every admissible nonempty proper projection."""

import json
import subprocess
from collections.abc import Iterator
from itertools import permutations
from math import perm
from tempfile import TemporaryFile


def _removed_paths(paths: list[list[str | int]]) -> Iterator[list[tuple]]:
    full = (1 << len(paths)) - 1
    descendants = {(): full}
    for index, path in enumerate(paths):
        for end in range(1, len(path) + 1):
            prefix = tuple(path[:end])
            descendants[prefix] = descendants.get(prefix, 0) | (1 << index)
    if any(descendants[tuple(path)] != 1 << i for i, path in enumerate(paths)):
        raise ValueError('record paths must be disjoint')
    for kept in range(1, full):
        # Remove the highest unused ancestor, keeping metadata on all retained branches.
        yield [
            path
            for path, members in descendants.items()
            if not (kept & members) and kept & descendants[path[:-1]]
        ]


def verify_indistinguishable(
    reference: str,
    mutant: str | list[str],
    source: str,
    paths: list[list[str | int]],
    *,
    reorder: bool = False,
) -> int:
    """Require at least one matching witness per projection. Optionally try every sibling order."""
    n = len(paths)
    if n < 2 or any(not path for path in paths):
        raise ValueError('expected at least two nonempty record paths')
    witnesses = [mutant] if isinstance(mutant, str) else mutant
    if not witnesses:
        raise ValueError('expected at least one rejection witness')
    if reorder:
        parent = paths[0][:-1]
        rows = json.loads(source)
        for key in parent:
            rows = rows[key]
        if not isinstance(rows, list) or paths != [[*parent, i] for i in range(len(rows))]:
            raise ValueError('reordering requires the complete array of sibling records')
        selections = (order for k in range(1, n) for order in permutations(range(n), k))
        expected = sum(perm(n, k) for k in range(1, n))
        projection = (
            f'{json.dumps(parent)} as $p | $source | '
            'setpath($p; [$selection[] as $i | getpath($p + [$i])])'
        )
    else:
        selections = _removed_paths(paths)
        expected = (1 << n) - 2
        projection = '$source | delpaths($selection)'
    alternatives = ','.join(f'[$doc | ({w}\n)]' for w in witnesses)
    program = (
        f'input as $source | reduce inputs as $selection (0; ({projection}) as $doc | '
        f'[$doc | ({reference}\n)] as $expected | '
        f'if ([{alternatives}] | any(. == $expected)) then . + 1 '
        'else error("no matching witness for projection: \\($selection)") end)'
    )
    with TemporaryFile(mode='w+', encoding='utf-8') as stream:
        stream.write(source + '\n')
        for selection in selections:
            stream.write(json.dumps(selection, separators=(',', ':')) + '\n')
        stream.seek(0)
        result = subprocess.run(
            ['jq', '-cn', '-L', '.', '--', program], stdin=stream, text=True, capture_output=True
        )
    if result.returncode:
        raise ValueError(f'rejection witness failed: {result.stderr.strip()}')
    count = json.loads(result.stdout)
    if type(count) is not int or count != expected:
        raise ValueError(f'expected {expected} projections, checked {count!r}')
    return count
