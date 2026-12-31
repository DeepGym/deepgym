### Fixed

- **`deepgym screen` now measures OpenAI models that have no effort levels.** It asked each of them for its highest level, which OpenAI refuses for such a model, so no attempt got a verdict. Without `--effort` it now asks them without a level, also behind a gateway that speaks OpenAI's API, and the report says `null` for their `effort`. With `--effort` the screen ends at the first refusal and says to leave that option out. If your own code gives an agent `effort=OpenAIMaximum()`, it works with such models too, also with `reasoning_summary=True`.
