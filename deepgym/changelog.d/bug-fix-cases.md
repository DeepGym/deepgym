### Fixed

- **A fix for whole numbers alone no longer gets full marks in `oss_python_fixes/range_equality`.** The bug report names `Fraction` and `Decimal` too, but no hidden case asked for them. Now cases ask for every type that a range can have. These wrong answers no longer get full marks either:
  - `range_equality`: two ranges counted as equal if they have the same first and last value, if they have two values each and the same first one, or if they are equally long and end with the same value.
  - `inexact_range`: `numeric_range(0, 1, 0.1)` was left as it was, since its start is a whole number, or `numeric_range(0.1, 5, 1)`, since its step is one. Or things that worked before no longer did: finding a whole number in a range of floats, finding a very large one, looking for NaN or infinity, or using what `index()` gives as an index. Or `len()`, `in` and `index()` read every value of a range of exact numbers, which the report wants to stay fast.
  - `distinct_permutations`: two items of one type that can't be compared, such as two dicts, gave an error. Or 1 and `True` counted as different beside an item without a hash. Or the answer sorted the list that it was given, or made every order and threw the duplicates away.
  - `empty_range`: `reversed()` gave a list, where Python wants an iterator.
  - `zip_broadcast`: a plain `ValueError` came in place of the `UnequalIterablesError` that the report shows.
  - `split_after`: the parameter `maxsplit` had another name.
- **In `oss_python_fixes/split_after`, a right answer could get a 0.** That hit answers that give no empty list for no items and `maxsplit=0`, as later versions of the library do.

### Changed

- **Grade answers to the six `oss_python_fixes` tasks again.** Their hidden cases have changed, so old and new scores can't be compared.
