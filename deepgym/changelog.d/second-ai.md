### Added

- `deepgym qa ENV --second-ai claude` lets Claude Code on your machine write answers to a gym that takes patches, right ones and wrong ones, without seeing its verifier. QA grades them and names those that it does not see as they were meant, with what a person needs to decide. The model provider gets the task, the files under `repo/` and the fix. Before each session, DeepGym checks that the second AI cannot read the verifier.

### Changed

- A passed `deepgym build` ends with the next steps in their order: try the gym with answers of your own, or of a second AI, before you open the grader, then read `verifier.py`, then approve.
