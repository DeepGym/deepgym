### Added

- `deepgym qa TASK --mode e2b --second-ai claude` lets Claude Code write answers to a Harbor task, right ones and wrong ones, on the machine that the task gives its agents. It sees no tests: before it starts, that machine is searched for a copy of them. Its scripts run at E2B only. [How it works](https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/authoring/second-ai.md#a-harbor-task).
- `--second-ai` also takes the full name of a model, such as `claude-sonnet-5-6`.
