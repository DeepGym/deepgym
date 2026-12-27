### Changed

- A run whose first model call fails has no verdict (`setup_error`), because the model has not said or done anything yet. Examples are a wrong model name, or a prompt that is too long for the model. Single-turn replies and most Claude Code runs worked like that already. The tool and computer agents and Codex graded such a run, mostly as a 0, and a screen counted it as a miss.
  - If you count those zeros, for example to compare models, you will see fewer of them. `deepgym screen` lists such attempts as unknown, with the error.
  - Every failure after the model's first output is graded as before. So is a first reply that went wrong by itself, for example one that ran into its output limit.
  - A single-turn reply or a Claude Code run is graded now if Anthropic answers the first call with an HTTP 400 that says "Output blocked by content filtering policy", because the model wrote something then. It had no verdict before, unlike the tool and computer agents.
  - A second run of a CLI agent in the same session is graded now if its first call fails for one of these reasons. It had no verdict before, although the agent had acted in that session.
