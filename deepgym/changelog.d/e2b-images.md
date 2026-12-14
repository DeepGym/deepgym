### Added

- Harbor tasks can build E2B templates from registry images or single-stage Dockerfiles. E2B and Modal request each phase's CPU and memory. E2B checks the actual allocation before execution.
- For a shared task with no declared output paths, E2B stops the agent's process tree and resumes a full VM snapshot in a fresh grader. Memory and disk survive, so services and detached processes can continue into grading. Use strict mode (PR #179) for training on public tasks.

### Changed

- E2B and Modal graders now go online when the task explicitly declares public internet. Their tests can run submitted code as root. Agent internet requires both task permission and an explicit host opt-in.
- Harbor tasks that declare CPU, memory or network fields have new `environment_sha256` and `grading_fingerprint` values. Stored runs no longer match, including runs for all 89 tasks in the upstream Terminal-Bench 2 revision checked.
