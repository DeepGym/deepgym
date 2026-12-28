### Fixed

- A right fix for a `swebench_pro` task could get 0, since 0.5.0, if the project's tests leave a process running that still writes into the repository. Such a run has `policy_sandbox_failure` as its `error_type` and `(exit 1)` in its `output`. Now the fix gets its score. An upgrade is enough; then grade such runs again. No wrong fix was paid because of this.
- A patch that blocks the hidden tests from being put back scores 0. With a Python before 3.12.4 in the task's image, some got no verdict instead. This holds for `swebench_pro` and for tasks whose repository is in their image.
