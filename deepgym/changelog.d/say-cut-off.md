### Changed

- **`deepgym screen` and `deepgym compare` say at the end how many attempts a limit cut off,** such as the model's output limit. They count as not solved, and until now only `policy_failures` and `truncated` in a task's line told them from wrong answers.
