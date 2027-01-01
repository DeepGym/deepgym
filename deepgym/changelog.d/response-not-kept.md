### Fixed

- **A session with `openai-tool` or `openai-computer` no longer counts as the model's 0 if the server refuses a request because it did not keep the model's last response.** OpenAI's API does that for an organization with zero data retention. Now the run has no verdict, and the reason says what to do. In an older report, such an attempt's `details` name the previous response. [What to do](https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/agent-harnesses.md#servers-that-keep-no-responses).
