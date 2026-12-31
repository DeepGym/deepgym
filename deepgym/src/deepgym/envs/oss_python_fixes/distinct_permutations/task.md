## distinct_permutations with incomparable items

Because `distinct_permutations` uses `sorted` and `<` it is not possible to input incomparable items.

This is unexpected since the documentation claims that `distinct_permutations` is equivalent to `set(permutations(iterable)`.

Example:
```
>>> set(itertools.permutations(["+","+",0,1]))

{('+', '+', 0, 1),
 ('+', '+', 1, 0),
 ('+', 0, '+', 1),
 ('+', 0, 1, '+'),
 ('+', 1, '+', 0),
 ('+', 1, 0, '+'),
 (0, '+', '+', 1),
 (0, '+', 1, '+'),
 (0, 1, '+', '+'),
 (1, '+', '+', 0),
 (1, '+', 0, '+'),
 (1, 0, '+', '+')}

>>> more_itertools.distinct_permutations(["+","+",0,1])

... more_itertools/more.py:742, in distinct_permutations(iterable, r)
--> 742 items = sorted(iterable)

TypeError: '<' not supported between instances of 'int' and 'str'
```

## Checkout

The reports above apply to `more-itertools/more-itertools` at `b42d339405ce226df6103b0b8d8ee9b6ee441328`. Return a unified diff against the following files. Preserve existing behavior outside the reported bugs. Incomparable items may also be unhashable, such as a list beside a number. For items that can be sorted, an equal one must still not take another's place: `[1, True]` gives `(1, True)`, not `(1, 1)`.

- [more_itertools/more.py](repo/more_itertools/more.py.txt)
