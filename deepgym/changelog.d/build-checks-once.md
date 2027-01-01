### Changed

- **A build checks the finished gym only once.** If exactly these files have passed the agent's own `deepgym qa`, the build takes that report. A line gives its time and the command that runs it all the same. If the reference or a control did not score the same on every run, the last check still runs. `deepgym qa GYM --approve` always runs every check.
- **A build names two faults at once**: if only the controls keep a gym from passing, it still tries the broken versions of the reference.
- The empty `.claude` folders that Claude Code leaves in a gym are not delivered with it.
