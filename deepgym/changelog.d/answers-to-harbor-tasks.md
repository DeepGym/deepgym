### Added

- `deepgym qa TASK --answers FOLDER` and `deepgym settle` take a Harbor task that has a `solution/solve.sh`. Its answers are scripts. If a right one does not get full marks, the file with what to settle holds all that the task's tests printed. [How it works](https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/authoring/qa-gate.md#answers-to-a-harbor-task).

### Fixed

- A `deepgym qa` that grades none of the kept answers, such as one on a gym that does not load, leaves the file with what to settle as it was.
