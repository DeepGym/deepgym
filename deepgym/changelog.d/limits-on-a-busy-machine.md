### Changed

- The limits of a run, `timeout` and `case_timeout`, count only the seconds in which the answer could work. They stand still while it wants to go on and other programs have every CPU, so a right answer no longer scores 0 because the machine is busy. Only one that keeps several CPUs at work can still run out of time then. An answer that hangs still scores 0. See [time limits](docs/authoring/verifiers.md#time-limits).
  - **No limit needs a change.** This is no reason to raise one that you lowered.
  - **By the clock a run may last up to three times its `timeout`.** If you end runs yourself, wait 5 seconds longer than that: 95 s for the default. A verifier that hangs by itself is ended then too, not after 35 s.
  - Sessions, exported Harbor tasks and benchmarks with a runner of their own go by the clock as before.
- After a time limit, `RunResult.stderr` says which one it was, how much CPU time the call used and how long it waited for a CPU.
