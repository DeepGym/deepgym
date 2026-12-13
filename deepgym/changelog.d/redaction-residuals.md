### Fixed

- The DeepGym UI now stores a job episode's error redacted with everything the episode showed, as its trace holds it or would, also when the episode's agent gave the error as it stopped or its session's close raised it, which the store alone redacted before.
- A build's record now keeps the error that ended the build, the gate's report and the gym's name and path redacted by the build's own redaction, which its session and authoring trace use, where it kept them whole.
- The DeepGym UI now logs a failed run's or job episode's error as it stores it, redacted, where it logged the raw exception.
- An empty `error_type`, which can hold no secret, is no longer redacted in a trace or in what the DeepGym UI stores, so a run, a job episode or a posted episode with one reads `verifier_error` again, as in 0.8.5, instead of `[REDACTED]`, and no verdict changes.
