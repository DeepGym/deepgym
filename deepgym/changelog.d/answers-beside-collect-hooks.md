### Fixed

- **If 0.8.28 graded an answer to a Harbor task with a collect hook, grade it again:** the score may be too high. On E2B and Modal outside strict mode, this concerns only a task that names a `user` for its agent. An agent's session is not concerned. `grep -rl --include=task.toml 'verifier.collect' YOUR_TASKS` finds the tasks with a hook.
