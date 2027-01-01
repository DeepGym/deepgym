### Added

- **`deepgym settle` takes the answer that a model gave in a run,** by the number of the run or its first 8 letters: `deepgym settle ./my_gym 3f9a1c2e --as right --by NAME --why TEXT`. The answer becomes a control of the gym, as one from `deepgym qa --answers` does, and its first line names the model and the run. `deepgym screen` ends with this command for the first answer that got less than full marks. Of a session the control holds what the model did, and QA plays it again. If the model ran commands there, `deepgym qa` asks for `--allow-local-exec` before it runs them on your machine.

### Changed

- If a right answer gets less than full marks, `deepgym qa` and `deepgym settle` also name the third way out: make the task clear where it can be read in two ways, as long as nobody has trained on the gym.
- `deepgym check` names `--mode e2b` in the command that approves a Harbor task, as it cannot be graded without a sandbox.
