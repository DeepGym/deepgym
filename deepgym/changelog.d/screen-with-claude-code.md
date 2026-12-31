### Added

- **`deepgym screen --agent claude-code` takes gyms that grade a single answer, so the Claude Code you already have is enough to see how hard such a gym is.** Each attempt asks it once on your own machine, in an empty folder, without tools and without your settings, at effort `max` and the model's upper output limit. It needs no API key, no SDK, no `--host-relay` and no `--allow-model-credentials`. A refused login or a lost connection is no verdict, and once the login's limit is reached no further attempt starts. Don't mix its pass rates with those of `anthropic-completion`: Claude Code adds notes of its own to the prompt. [The Claude Code you already have](https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/screen.md#the-claude-code-you-already-have).
- **A build that passes ends with two more commands:** the one that shows whether the gym is too easy, with the Claude Code you already have or else with an API key, and the one that lists the gym in the DeepGym UI.

### Changed

- **`deepgym screen` names what is in the way in the order that helps.** It says first that an agent can't run a gym, and which one can, before it asks for a missing option, SDK or key. Without `--mode` it says what you can choose.

### Fixed

- **A build no longer names the wrong answers that its agent wrote right above the line that asks you for your own.** The `controls` line says how many there are. The saved report still names them.
