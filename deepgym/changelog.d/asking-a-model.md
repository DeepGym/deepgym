### Fixed

- **Asking a model through the `openai` client no longer counts as reading the agent's work.** If the model's server fails before a session's verifier has opened that work or the agent's reply, the run has no verdict.
