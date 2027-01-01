### Added

- `AnthropicToolAgent` takes `thinking_tokens`: how long a model without adaptive thinking, such as Claude Haiku 4.5, may think, in tokens.

### Fixed

- **Jobs in the UI and `deepgym screen` now work with Claude Haiku 4.5 and Claude Opus 4.5 through Anthropic's API, for single answers and in sessions.** Neither model takes adaptive thinking or more than 64,000 output tokens, and Haiku 4.5 has no effort levels. The agents on Anthropic's API counted on more than that, so a job had no result and an attempt in a screen no verdict. Each model is now asked for what it takes: it may think for as long as its output limit lets it, as in Claude Code, and Opus 4.5 is asked for its highest effort too. With an API key, a screen now also runs Claude Code in a sandbox with Haiku 4.5. With `--effort`, a screen of a model without levels ends before the first attempt and says to leave that option out. Computer use still needs a newer model.
- **A job in the UI asks a Claude model on Anthropic's API for the highest effort and the most output that it has,** as `deepgym screen` does. It asks Anthropic once for both. If that doesn't tell, as behind some gateways, it asks for effort `max` and 128,000 tokens, as before.
