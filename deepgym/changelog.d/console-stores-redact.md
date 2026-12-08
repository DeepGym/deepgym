### Fixed

- The DeepGym UI now stores a run's result and error, and a job episode's error and the error type of its grade, redacted by the same rules as a trace instead of bare, so an error type DeepGym does not define reads `[REDACTED]` there as it does in a trace.
