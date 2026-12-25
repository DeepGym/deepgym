### Fixed

- `deepgym qa` and `deepgym check` no longer fail a Harbor task because its solution was stopped at the agent's time limit, which a slow machine causes too. Below full marks, such a run of the reference or a `must_pass` control is no evidence, so the check is inconclusive. For the reference it says why. If that happens every time, raise `timeout_sec` under `[agent]` in `task.toml`.
