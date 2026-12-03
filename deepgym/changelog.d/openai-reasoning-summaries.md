### Added

- `OpenAIComputerAgent` and `OpenAIToolAgent` take `reasoning_summary=True` to ask for a summary of the model's reasoning (`reasoning.summary` `auto`); the trace keeps it in each recorded response. It is off by default, as before. OpenAI refuses a summary to an organization it has not verified, with a 400 that names `reasoning.summary`: when the switch is on, such a run ends as `setup_error`, with no verdict, at whatever turn. Any other 400 keeps its ending. See `docs/agent-harnesses.md`.
