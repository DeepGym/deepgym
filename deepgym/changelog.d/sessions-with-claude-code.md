### Added

- **`deepgym screen --agent claude-code` lets the Claude Code you already have work in a gym that is a session, without an API key.** It runs on your machine, in an empty folder, and gets the tools of the gym and none of its own: a shell, or the API tools that the gym declares. All that the model does happens in the gym's sandbox, which never sees the login. That needs no `--host-relay`, no `cli_provider_egress` and no CLI in the image, and works with every `--mode` that has a sandbox. Its traces say `claude-code-outside`, since a Claude Code inside the sandbox is another harness. [The Claude Code you already have](https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/screen.md#the-claude-code-you-already-have).

### Changed

- With `--host-relay` or `--allow-model-credentials`, `--agent claude-code` still runs inside the sandbox of a session. Without them it was refused before.
- A build that ends with a gym in which an agent works step by step now names the command that shows whether it is too easy, as for any other gym.

### Fixed

- If your Claude Code reaches its model through a gateway that can't stream, `deepgym screen --agent claude-code` says that. It named the start of the model's answer as the reason of the failure.
