### Added

- `GET /api/traces/{trace_id}` says why the agent stopped, for the trace of a DeepGym UI job episode: `termination` is the episode's own value (`turn_budget`, `time_budget`, `cost_budget`, `output_limit` and the rest). So a truncated trace names the budget or output limit that ended it, and `session_done` when the environment's `max_steps` did. It is null for a trace no job episode was written to, while that episode runs, and when it failed.
