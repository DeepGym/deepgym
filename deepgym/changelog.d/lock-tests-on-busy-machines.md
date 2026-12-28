### Fixed

- In `empty_range`, `inexact_range` and `range_equality`, an answer that loses the lock of `serialize` or `concurrent_tee` fails on a busy machine too. With 100 runs at once it could pass, as its threads did not meet.
