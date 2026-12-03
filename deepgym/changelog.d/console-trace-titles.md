### Added

- Each row of `GET /api/traces`, and `GET /api/traces/{trace_id}`, has a `title`: the registered environment's `name` where the trace's recorded `environment` is one of its `recorded_names`, else the environment name given to the last console episode recorded from the trace (`record_episode(environment=...)`), else the recorded name. A trace of `osworld/4de54231` reads "Fill a ramp" rather than `4de54231` on a machine where the gym is registered. Filter and key on `environment` as before.
