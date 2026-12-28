### Changed

- A run with a `timeout` of less than 5 seconds may now last 10 seconds more than that by the clock, where it was three times the `timeout`. So a busy machine has the time to start its answer. An answer that never ends still stops once it has had its limit. On a full machine that can take all of the longer time. A verifier that hangs is ended up to 8 seconds later than before. If you wait for runs yourself, see [how long a run may last](https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/authoring/verifiers.md#time-limits).
