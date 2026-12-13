### Fixed

- `record_episode(db_path=...)`, `create_app(db_path=...)`, `read_traces`, `read_held_traces` and `read_trace_ids` in `deepgym.console.episode_store`, and every console store now take a database path given as a `str`, where they raised `AttributeError` before reading or writing anything.
