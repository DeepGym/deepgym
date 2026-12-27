### Changed

- `deepgym qa` calls its list "Cases that each answer failed, and why", as it comes after an environment that passes, too. For a set, and with `--all`, it names one of the lists, that of a broken environment first, and says how many have one.
- `deepgym check` with the name of a set says how many checks an environment passed, not only what the last one found.

### Fixed

- `deepgym run` prints the error alone when there is no environment to run: the name is unknown or stands for a set, or the environment does not load. An empty result stood above it. The exit code is still 2, and `--json` prints the whole result as before.
