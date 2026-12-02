## numeric_range: single-value ranges with different steps compare unequal (unlike range)

`numeric_range` is documented as "an extension of the built-in `range()` function", but it disagrees with `range()` about single-value ranges:

```python
>>> range(2, 3, 1) == range(2, 3, 5)                    # both hold [2]
True
>>> numeric_range(2, 3, 1) == numeric_range(2, 3, 5)    # both hold [2]
False
```

A step doesn't shape a range that holds a single value, so `range()` ignores it. `numeric_range.__eq__` **already** mirrors `range` for the *empty* case (an empty range equals any other empty range regardless of step) — the single-value case is the same boundary and looks like it was just missed.

This is exact for the types where it matters (ints, `Fraction`, `Decimal`), so it isn't a float-tolerance question.

One thing worth flagging up front: fixing `__eq__` forces a matching change to `__hash__` (else `a == b` would not imply `hash(a) == hash(b)`), and `test_hash` currently pins the single-value hash to include the step, so that expected value changes too. The empty-range special-case that this mirrors was itself added in #363.

I have a fix drafted — happy to open it as a PR if this is a change you'd want, or to drop it if you'd rather keep the current behavior.

## Checkout

The reports above apply to `more-itertools/more-itertools` at `da37f9de442b69fbcaa9f54fb042c2a6999473a6`. Return a unified diff against the following files. Preserve existing behavior outside the reported bugs.

- [more_itertools/more.py](repo/more_itertools/more.py.txt)
