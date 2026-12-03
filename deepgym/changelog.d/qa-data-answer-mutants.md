### Added

- `deepgym qa --mutants` and `deepgym build` test data answers too. For a multi-turn gym
  whose reference writes JSON, CSV or text files with `write_file` and takes no other
  action, and for a single-turn answer that is a JSON object or array, QA grades wrong
  versions of the file: two values swapped, or one step passed between two numbers, so
  that totals stay the same, one number raised by one in its first digit, one string in
  JSON or a table cell respelled, one key or row dropped. Each must miss full marks,
  whether or not the verifier marks it as passed. A verifier that pays each value on its
  own passes, and so does one that reports a wrong file as the answer's error. A wrong
  version that earns full marks fails `mutants_killed` and is listed. A built data gym
  whose verifier refuses them all now passes, where it used to end inconclusive. For a
  multi-turn gym, exit 3 remains for an output QA can make no wrong version of, and for a
  replay that got no verdict. Every wrong version is graded, with no sampling: two to
  five runs for each value in the file. Code mutants of a literal `dict` or `list` now
  use the same rule for a pair of values. Two numbers pass a unit each way also where
  float rounding hid it before (`0.1` and `0.2`), though not to or from a float too large
  to hold it (`1e18`), and they keep the way they are written (`2.50`, not `2.5`). Two
  equal numbers of different type (`1` and `1.0`) no longer swap. A number written in
  hex, octal or binary, a complex number and a negative with a space or brackets after
  its sign (`- 5`, `-(5)`) still swap and no longer pass a unit. The built-in
  `cyber/web_path_traversal_toy` verifier took an answer with no `method` for a GET and
  paid it 1.0. That answer now scores 0.
