### Fixed

- `deepgym screen` no longer spends model attempts on a task its grader cannot grade. Before the first attempt it grades each task's untouched start state once, with the same verifier on the same backend and no model call: an empty answer for a single-answer task, an empty script and then `tests/test.sh` for a Harbor task, and for a session a grade as soon as it starts, with no step on its record. A verifier that errors, does not finish or prints output that does not parse there (such as a session verifier that prints `details` as an object, whatever it read of the work directory), or a sandbox that fails, stops the task with a plain message, and so does a start state that already passes. Each task record keeps the result as `start_state` (report `schema_version` 3), and the task's printed line shows it. `--skip-start-state` turns the check off. A verifier that crashes once it has read the work, or a single-answer verifier whose verdict does not parse once it has read the empty answer, gives the start state a judged 0 `solution_error`, and that task goes on; the screen docs say how to spot it.

### Changed

- The verifier docs now say that `details` is a string or null. Any other value makes the verdict unreadable, which is unchanged: no verdict before the solution's output is in play, and the agent's judged 0 (`solution_error`) after.
