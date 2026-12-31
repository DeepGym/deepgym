### Fixed

- **A right answer no longer loses a case because the end of its `input` comes too late.** That could happen if a verifier called `run_solution()` with an `input` in threads, started processes by `fork` at the same time, and far more runs went at once than the machine has CPUs. An `input` larger than a pipe holds (64 KB as a rule) can still end too late then: let fewer run at once.
