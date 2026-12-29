### Fixed

- A Harbor task's collect hooks, `[[verifier.collect]]` in its `task.toml`, now run when the agent is done, as in Harbor. Every version so far ignored them, so a right answer could score 0 for want of a file that only they make. A hook that fails is named with the end of its output. [How they run](https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/environments/importers.md#collect-hooks). `grep -rl --include=task.toml 'verifier.collect' YOUR_TASKS` names the tasks it concerns. Grade their answers again. An agent's session has to run again, and an approved task needs a new approval.

### Added

- `deepgym harbor import`, `run`, `qa` and `screen` warn when a Harbor task has something that Harbor follows and DeepGym doesn't, such as a `healthcheck`, `env` or `gpus` under `[environment]`, or a compose file. A score can depend on it.
