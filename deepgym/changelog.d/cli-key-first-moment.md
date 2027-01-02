### Fixed

- **The provider's key stays with Claude Code or Codex from its first moment, also for processes that an earlier step left running.** From 0.8.5 to 0.8.34 that held only once the CLI had started. This concerns runs with `allow_model_credentials=True` in which the agent had acted before the CLI started, in an environment of your own or in a Harbor task whose agent is not root. With the host relay the key never enters the sandbox. The CLI's process itself is now out of reach from its start, with the relay and in strict mode too.
