### Added

- `GET /api/jobs` rows, `GET /api/jobs/{id}` and each of its `environment_stats` rows gain `partial`, the judged episodes that did not pass and scored above 0, and `no_verdict_reasons`, a list that gives each `error_type` of the episodes without a verdict with its `count` (`[{"error_type": "sandbox_error", "count": 2}]`), most frequent first, then by `error_type`. Before, both could only be worked out from a job's own episodes, so a list of jobs had neither. The DeepGym UI reads the reasons as that list, also where it works them out from the episodes itself.
