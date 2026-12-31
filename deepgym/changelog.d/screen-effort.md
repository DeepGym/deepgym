### Added

- **`deepgym screen --effort high` lets a model think less than it can.** Without it each model is asked for its highest effort, as before. Some then think until they reach their output limit and never finish an answer, and the last line says `not measured` and names this option. It takes `low`, `medium`, `high`, `xhigh` or `max`, for every agent but `codex`, and not with `--gate`. The report, each trace and the line on the difficulty name the level. [Screen](https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/screen.md).
