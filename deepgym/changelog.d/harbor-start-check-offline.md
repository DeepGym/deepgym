### Fixed

- A Harbor task whose verifier has no network now has the check that `tests/test.sh` can start run in the same offline network namespace as `test.sh`. The check ran outside it, so a namespace that failed on the grader showed only once `test.sh` ran on the submission, and every attempt scored the agent's judged 0, the reference included. Such a task is now broken: the run has no verdict (`verifier_error`), and the submission is not restored. See `docs/environments/importers.md`.
