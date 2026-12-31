### Changed

- **`deepgym run`, `check` and `qa` now say before the run if a Mac cannot grade a gym's answers.** With `--mode local` on macOS, an answer that starts other programs gets no verdict (`allow_subprocess=True` in `verifier.py`). An answer in JavaScript is one, since Node has to run it. Use `--mode docker`, `e2b` or `modal` for such a gym, or a Linux machine.

### Fixed

- **Node starts in the commands of a Codex build on a Mac.** Since 0.8.9 it ended with "OpenSSL configuration error", whether it came from Homebrew or from nodejs.org, so the agent could not run any JavaScript of your project. The system's `perl` and `ruby` start again too, and with them programs such as `shasum` and `json_pp`. In a Claude Code build that was only `ruby`. [What a build's commands can read](https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/authoring/build-with-an-agent.md#what-commands-can-read)
