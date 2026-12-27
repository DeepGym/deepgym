### Added

- An attempt without a verdict has `details` in the report of `deepgym screen`: what the failure said.

### Fixed

- `deepgym screen` says why it measured nothing. If the SDK for the model is missing, it says how to install it and starts nothing. If it finds no API key or login, it warns before the first attempt. If attempts get no verdict, as with a refused key, a wrong model name or no credit, the reason stands below the table (on stderr), once with the number of attempts. Until now it printed only "0 valid" and "8 without verdict".
- `deepgym screen` exits with 2 when nothing was measured, also when the start state stopped every task. It exited with 0.
- A model name that Anthropic does not know counts as `setup_error` in the report, as it does with OpenAI. It counted as `unknown_error`.
