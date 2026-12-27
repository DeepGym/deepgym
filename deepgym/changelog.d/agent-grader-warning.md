### Added

- `deepgym check` and `deepgym qa` say, as `deepgym run` does, that an agent wrote a grader which they are about to run on your own machine. It is one line on stderr for the whole command, also for a set of gyms, and names them. The JSON of `deepgym qa --json` does not hold it.
