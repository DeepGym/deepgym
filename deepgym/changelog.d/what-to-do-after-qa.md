### Changed

- `deepgym qa` says what is wrong with each answer that waits for you, on a line below its name. After the command that settles an answer it says what that leads to, and `deepgym settle` says what to do if QA fails then. If only a script in `controls/must_zero/` is missing for a Harbor task, the output ends with that and a link.
- A `deepgym qa` that passes with [kept answers](https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/authoring/qa-gate.md#settle-an-answer) says that these score as they should, that this tells nothing about new ones, and how to get some.
- A second AI is told to begin its last words with what the task's own solution does although the task rules it out, if it has seen that, and to speak of your files and not of those on its machine.
