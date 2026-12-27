### Changed

- A `deepgym build` whose gate could not run, for example because Docker stopped meanwhile, exits 2. It exited 1, the code of a gym that failed. If a script of yours reads that code, look at it. The build's status is `gate_not_run`, as before.
- `deepgym run-batch` and `deepgym eval` exit 2 when no answer got a verdict, for example because the sandbox provider refuses the key. They exited 0.

### Fixed

- `deepgym qa`, `check`, `screen`, `run-batch` and `eval` exit 2 when the sandbox that `--mode` names can't be used here: Docker is not installed or does not answer, an SDK is missing, or Daytona has no key. They exited 1, so a script over many gyms could throw good ones away. In `deepgym run --json`, `error_type` is `sandbox_error` then. It was `verifier_error`.
- `deepgym qa --model` exits 2 when `OPENAI_API_KEY` is missing or the model's endpoint refuses the request. It exited 1.
- DeepGym tells apart that Docker is not installed, that it does not answer, and that your user may not use it, and says what to do about each. Before, it always said to start Docker, also in `deepgym build`.
- A key for a sandbox provider with a character that no key has is refused at once. The error says where the key is, and never shows it. If your key had a character that doesn't belong there, change it, and look for it in `~/.deepgym` and your CI logs.
- If a key is missing or refused, DeepGym says that the provider got no valid one. It called a missing key refused.
