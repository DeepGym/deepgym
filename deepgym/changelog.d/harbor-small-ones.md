### Changed

- A command that gets a folder of Harbor tasks in place of one task says so and names one of them. If the command also takes a name, it says how to give the folder one. `deepgym check` listed what a gym would need there, `run` and `qa` said "task.md not found", and `harbor grade` named a missing file.
- `deepgym harbor grade` says why a patch was not applied: it does not fit the code in the image (exit code 1 of `git apply`), or git most likely can't read it (128). An empty name for `--reference` or `--patch`, as from a variable that is not set, is an error. An empty `--reference` was ignored.
