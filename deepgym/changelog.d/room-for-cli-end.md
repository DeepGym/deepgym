### Fixed

- **A Claude Code or Codex run that fills the sandbox's disk is graded for its work.** If the disk was still full when the CLI ended, the run could end as `The CLI supervisor died after it started the CLI`, a 0 that no verifier gave, or lose the CLI's last event. DeepGym now sets up to 64 MB of disk room aside for the CLI's output and the run's end before the CLI starts. Longer output is kept as before.
