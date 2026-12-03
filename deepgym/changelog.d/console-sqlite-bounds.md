### Fixed

- The DeepGym UI's routes refuse a number SQLite cannot hold. `offset` or `limit` past 2**63 - 1 on `GET /api/runs`, `/api/jobs`, `/api/episodes` and `/api/tasksets` answers 422, as it already did on the trace, label, queue and dataset lists. `repeats` past that bound on `POST /api/jobs` answers 422 too. Both answered 500. The frame number of `GET /api/episodes/{id}/frames/{n}/screenshot` is checked the same way: below 0 or past that bound answers 422. It answered 404 for a negative frame and 500 for one SQLite cannot hold.
