### Fixed

- The API server answers 504 with the reason when a verifier does not end in time. It answered 500, as if the server itself had failed. A session whose setup does not end in time gets 504 too, and no longer 400. The [guide](https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/api-server.md#when-a-run-gets-no-verdict) says what each code means.
- `AsyncDeepGym(api_url=...)` raises `VerifierError`, `SandboxError` or `TimeoutError` from `deepgym.exceptions` with the server's words, as it does without a server. It raised an `httpx.HTTPStatusError` that did not give the reason, so code that catches that has to catch `DeepGymError` too. In its `run_batch`, a run that did not end in time has the `error_type` `timeout`, where it had `unknown_error`.
