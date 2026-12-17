### Changed

- A session that stops the agent before grading now refuses, when it starts, a sandbox whose own hard limit on processes is under `deepgym.session.AGENT_TASKS` (512). Before, every shell command the agent sent there failed with exit code 125.
- The MBPP importer and the verl GRPO example now read MBPP and Qwen3.5-0.8B at fixed revisions. Set `MODEL_PATH` to train another model.

### Fixed

- When a session's final verifier could not be put in place and its folder was missing, the free-room check failed as a whole, so a full `/tmp` went unreported and the episode got no verdict instead of the agent's judged 0. A folder that can't be measured is now skipped and the others still count.
- The verl GRPO example's `run.sh` now asks for `E2B_API_KEY` when `tools.yaml` quotes `e2b`, has a comment after it or uses Windows line endings, and passes `trainer.logger=[console]` quoted, so a file in the current folder can't change it.
