## Inconsistent behavior of split_after when maxsplit=1

I'm seeing what appears to be inconsistent behavior with `split_after` when I specify a `maxsplit` of 1. Here's what I see with no `maxsplit`:
```
>>> tuple(split_after([1], lambda x: x == 1))
([1],)
```

And I see the same result with `maxsplit == 2`:
```
>>> tuple(split_after([1], lambda x: x == 1, maxsplit=2))
([1],)
```

However, `maxsplit == 1` gives my an unexpected second result in the tuple:
```
>>> tuple(split_after([1], lambda x: x == 1, maxsplit=1))
([1], [])
```

Do I just misunderstand how `split_after` is supposed to work? If so, how should I know when to expect an empty list like that?

## Checkout

The reports above apply to `more-itertools/more-itertools` at `6793bd3e4ed15318746ed2511733f12a9932eb64`. Return a unified diff against the following files. Preserve existing behavior outside the reported bugs. `split_after` must still yield each list before it reads the next item. Once `maxsplit` is reached, it must not call `pred` again. If `pred` raises an error, even a `StopIteration`, the caller must get an error too.

- [more_itertools/more.py](repo/more_itertools/more.py.txt)
