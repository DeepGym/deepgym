### Added

- `deepgym check` takes the name of a set too, such as `oss_python_fixes`, and checks every environment in it. It prints one line for each, and the worst result is the exit code.

### Changed

- `deepgym run` with the name of a set names the environments in it and exits with 2. It scored the answer on the first one. A set of one environment still runs.
- `deepgym qa` checks an environment that you name twice only once, so `--json` has one report of it.

### Fixed

- `deepgym qa` with the name of a set checks every environment in it. It checked only the first one and printed that result for the whole set. The others were not checked, so a set could read `PASS` with broken environments in it. If you checked a set by its name, run `deepgym qa NAME` again. Each environment now gets its own row and report, and the worst result is the exit code.
  - Every environment in the set runs now. A set of 20 takes about 20 times as long, and with `--model` costs about 20 times as much.
  - An environment that QA skips, such as a computer-use one without a desktop, leaves the set undecided (exit code 2).
  - Sets are what you registered with `deepgym register` (`local`, or the name you gave with `--as`) or with `deepgym harbor import --register NAME`, imported benchmarks such as `humaneval`, and `envs`. It was like this since `deepgym qa` came with 0.4.0.
  - The old report of a set, `~/.deepgym/qa/NAME.json`, holds the result of its first environment only. The DeepGym UI still lists it under the set's name and counts it as one more environment, so delete the file.
  - Approvals are not affected, since `--approve` takes one folder.
- `deepgym qa` takes the names `oss_python_fixes` and `cyber`. It ended with "task.md not found".
