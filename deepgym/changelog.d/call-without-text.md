### Fixed

- With `openai-tool` behind LiteLLM up to 1.100, a session no longer ends when a Claude model calls a tool without a word beside it. Such a run was counted as not solved.
