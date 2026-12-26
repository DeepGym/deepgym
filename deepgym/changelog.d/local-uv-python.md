### Fixed

- On Linux, local runs work with DeepGym in an environment that `uv` made, with `uv venv` or `uv tool install`. The local sandbox lacked uv's link to its Python, so `deepgym qa`, `deepgym check` and each other local run ended without a verdict ("the isolation launcher exited 127"). In 0.4.1 and 0.4.2, where this began, such a run gave a right answer 0: score those again. Environments from the system's `python3 -m venv`, sandbox providers and macOS were not affected.
- Where the local sandbox does not have the Python that runs DeepGym, the error says so, with what to do.
