### Added

- **DeepGym warns if a server seems to forget the conversation of a session with `openai-tool` or `openai-computer`.** Ollama, and LiteLLM before 1.113.0 without a database, answer each request, but from the second one on their model no longer sees the task. The sign is that the server counts fewer input tokens for a later request than for the first one. The warning comes once for each model, and the scores stay as they are. It can't catch every such run. [What to do](https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/agent-harnesses.md#servers-that-keep-no-responses).
