### Fixed

- **If an agent's `write_file` names a path that no file can have, the agent is told so and its episode goes on.** `dg.run_episode` with a function of your own raises an `ActionError` for such a path, as it does for every other action that is refused. It returned a 0 before.
