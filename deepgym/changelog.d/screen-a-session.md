### Added

- **`deepgym screen --agent anthropic-tool` and `openai-tool` take gyms in which the solver works in a shell.** That is what a build from your own records often makes: a folder with files, and a job to do there. The model gets the shell actions that the gym allows, such as `bash` and `write_file`, and each call runs in the sandbox. The two agents could only call declared API tools before. With `--mode local` a session has no sandbox, so such a screen is refused there. [In a session with a shell](https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/agent-harnesses.md#in-a-session-with-a-shell).
- `session.step(action, only_done_ends=True)`, for an agent loop of your own. Without it, a command that prints a line `DONE`, or a line of JSON with `"done": true`, ends the episode, and what is there at that moment is scored. It is enough that the line is in a file that the model looks at. DeepGym's own agents pass it with each shell action: only the model's own `done` ends their runs.

### Changed

- If an agent can't run a gym, `deepgym screen` now lists the ones that can.
- `deepgym screen` says below its table why an attempt ended early and counts as not solved, for example because the provider refused a request that had become too long. Until now the task's line only counted such attempts, as in `policy_failures=error:2`. The reason is also in the attempt's `details`, and in `Trace.error` of any episode that `play_episode` ran.

### Fixed

- If a model says its answer and then calls `done` with no other word, that answer counts. Until now a final verifier that reads the reply got an empty one from `anthropic-tool` and `openai-tool`, so a right answer scored 0.
