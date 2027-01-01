### Added

- **DeepGym warns if a server seems to have lost or cut the conversation of a session with `openai-tool` or `openai-computer`.** Ollama, for one, cuts a conversation that is longer than its context, and says nothing. The sign is that a server counts fewer input tokens for a request than for an earlier one. The warning comes once for each model, and the scores stay as they are. It can't catch every such run. [What to do](https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/agent-harnesses.md#servers-that-keep-no-responses).
