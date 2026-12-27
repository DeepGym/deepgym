### Added

- `deepgym harbor grade TASK --reference fix.diff --patch other.diff` grades the right patch first and alone. If it does not score 1, the command ends there, says why and exits with 1. Before, a task whose tests never ran gave every patch a 0, with exit code 0.

### Changed

- `deepgym harbor grade` shows `wrote no reward` in place of `scored` when `tests/test.sh` ran and left no reward. The 0 beside it is DeepGym's: either this patch stopped the tests, or they are broken, which the reference shows. With `--json`, `reward_written` is false then, and `verdict` stays `scored`.
- When `tests/test.sh` ends with another exit code than 0, 1 or 2, the run says whether it wrote a reward: "ended with exit 127 and wrote no reward", or "ended with exit 5, so the reward it wrote does not count (only after exit 0, 1 or 2)".
- If the `reward.json` of a Harbor task has no `reward`, the score is the mean of its numbers, as before. The run says so now, and of which numbers: "reward.json: 0.5, the mean of right, warnings, coverage".
- `deepgym qa` says what is missing when the 0 of a shortcut proves nothing for a Harbor task, because its tests write the reward alone: a number for each test in `reward.json`.
