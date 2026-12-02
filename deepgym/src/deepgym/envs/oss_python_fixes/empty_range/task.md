## Minor bug in numeric_range()

The code for `__reversed__` needs a special case for empty ranges.

An empty regular range, `list(reversed(range(0)))`, returns an empty list.  In contrast, an empty numeric range, `list(reversed(numeric_range(0)))` raises an `IndexError`.

## Checkout

The reports above apply to `more-itertools/more-itertools` at `247e15b3a489d5805375c95dfa79486c9bd0eb1b`. Return a unified diff against the following files. Preserve existing behavior outside the reported bugs.

- [more_itertools/more.py](repo/more_itertools/more.py.txt)
