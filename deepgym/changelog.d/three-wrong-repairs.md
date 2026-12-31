### Fixed

- **More wrong repairs of four tasks in `oss_python_fixes` no longer get full marks.** They cure the report's own example, but leave out a part of it or break something that worked before. New cases ask for that:
  - `range_equality`: two very long ranges are compared and hashed without reading their values, unequal ranges with the same hash stay unequal, equal ones of whole numbers and of floats have the same hash, and a range without an end can still be made.
  - `distinct_permutations`: items of one type can be impossible to sort too, equal items are found among dicts and beside items without a hash, and `[1, True]` still gives both. An answer whose Python code goes through all the orders ends with an error, for many equal items and for a small `r`.
  - `split_after`: there is no limit on the number of splits, and an error that the predicate raises is never swallowed.
  - `zip_broadcast` with `strict=True`: a `repeat()` that ends counts like every other input, an input's own error reaches the caller, and each tuple comes before the next items are read.

  The texts of `split_after` and `distinct_permutations` have one more sentence each about what has to stay. Grade answers to these four tasks again before you compare them with new ones.
