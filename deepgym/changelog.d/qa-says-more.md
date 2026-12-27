### Changed

- `deepgym qa` names each key in a Harbor task's `task.toml` that it ignores, as `deepgym run` and `harbor import` do: `artifacts` below `[environment]`, for example, which has to stand at the top of the file.

### Fixed

- `deepgym qa` says why it skips an environment that you name. The screen showed `SKIP` alone. For a Harbor task without `solution/solve.sh` the reason is that now, and no longer that its benchmark has a runner of its own.
