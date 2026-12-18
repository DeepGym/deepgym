### Added

- `deepgym check TASK --mode e2b` checks a Harbor task folder with no model. It builds the task's image on E2B, then checks that `solution/solve.sh` scores 1.0 and that the empty answer scores 0.0 when `tests/test.sh` grades them, as a run is graded, and checks the folder's approval as other modes do. It prints one line with both scores, keeps the build, solve and grade logs in `~/.deepgym/checks/TASK` or the folder `--logs` names, deletes every sandbox and template it started, and exits 1 when a check fails. An image that is not built, because its build failed, its registry has no public copy of it or E2B can't run the task as it asks, is reported as a failure with the reason, not as a score; when E2B itself fails during the build (unreachable, a 5xx or 429 answer, our key or payment refused), the result is inconclusive, exit 2.

### Changed

- `deepgym harbor import` now says how many tasks were parsed, not how many are valid: it builds no image. Its summary points to `deepgym check TASK --mode e2b`.
- `deepgym check` on a Harbor task folder in a mode other than `e2b` says that nothing ran, and its help says what the command does on a Harbor task.
- When `deepgym qa` finds no shortcut check for a Harbor task, the message names `validation/canaries/*.sh` beside `controls/must_zero`.
- The Harbor docs list the `reward.json` rules: every label becomes a reward component, only the score must be from 0 to 1, and a value that is not a number, a NaN or an infinity makes the reward a judged zero.
