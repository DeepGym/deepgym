### Added

- A trace names its job. Each row of `GET /api/traces`, and `GET /api/traces/{trace_id}`, has `job`: the `id` and `name` of the DeepGym UI job whose episode was written to the trace, or null when no job's was. `GET /api/traces?job_id=` lists the traces of one job, with the other filters, the sort and the paging as before. Each attempt `GET /api/attempts` lists from a trace carries the same `job`; a solution run has none.
