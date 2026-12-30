### Added

- A wrong answer to a Harbor task can bring a script that shows its mistake, `off_by_one.show.sh` beside `off_by_one.sh`. If the answer gets full marks, `deepgym qa` runs that script after it, after the task's solution and after each right answer that it knows, and the file with what to settle says what it prints. `--second-ai claude` writes one for each wrong answer. [How it works](https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/authoring/qa-gate.md#answers-to-a-harbor-task).
