### Added

- An inconclusive check of a QA report has a `reason`: why it could not decide, in a sentence, without what the runs printed. Its `details` hold that too. Of an unexpected error, such as a provider's that its API key is missing, it is the first line.

### Changed

- The `controls` check of `deepgym qa` says in plain words why a run got no verdict, where it gave `error_type=...` and `exit_code=...`. A reason that several controls share is given once, whatever their kind, and so is one traceback from several local runs.
- In local mode a Harbor task says that it needs the mode `e2b`, whether its image has to be built or not. A run of it raises `IncompatibleTaskError` in both cases, where a prebuilt image gave `SandboxError`; this includes Terminal-Bench tasks. QA of a computer-use gym names the modes it needs first.

### Fixed

- In the DeepGym UI, the QA page gives the reason of an inconclusive gym on one line, and the line at the top of a report takes two at most, at any width. It says why the first undecided check could not decide, names that check, whose details hold what the runs printed, and says how the checks ended.
- On the QA page, a Harbor task that could not start and has no shortcut control gives that reason, where it said `Skipped: stub_fails, hack_resistant`.
- The QA report page of a gym that is not checked yet names the mode that the gym needs, as the gym's own QA tab does. If the gym could not be looked up, the page says so and gives no command.
- The QA tab and the New job dialog recognize a Harbor task by its type and its tag, not by the tag `harbor` alone, which any author may give.
- QA reports, logs and stored results are cleaned of credentials as traces are. A sandbox provider's key that holds a line break is refused at the start. Reports saved by an earlier version stay as they are: if you shared one that holds a key, replace the key.
