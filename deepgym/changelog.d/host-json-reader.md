### Fixed

- These files, nested too deep for Python's JSON reader, no longer stop DeepGym with a `RecursionError`:
  - `deepgym check` on a folder whose `metadata.json` is nested that deep reports a failed `metadata` check, `metadata.json is not valid JSON: nested too deep to read`. Hashing that folder for an approval (`deepgym qa --approve`, the `approval` check) reads it as listing no support files, as it does any `metadata.json` that isn't JSON.
  - `verify_dataset` reports such a line in a verdicts file as a trace that is not its split's entries, a `DatasetMismatchError`.
  - A `registry.json` in the registry cache makes listing environments raise `DeepGymError` (`Failed to parse registry ...: nested too deep to read`), as a `registry.json` that isn't JSON does. Registering into a benchmark whose `registry.json` is nested that deep raises `ValueError`.
  - A build record (`<id>.json` in the builds folder) is logged and skipped, as one that isn't JSON is.
  - A line of a `deepgym dataset build --labels` file is refused with `ValueError` (`line N is not JSON: nested too deep to read`).

### Changed

- A dataset manifest or a trace record nested too deep for Python's JSON reader is now refused with the reason `nested too deep to read`, where the error used to quote Python's `maximum recursion depth exceeded`.
- The JSON files above, environment folders' `metadata.json`, `variants.json` and `reference_actions.json`, dataset manifests, trace records, build session lines and QA's JSON answer mutants are now read with the same reader as text a verifier, a policy or the sandbox wrote (`deepgym.json_reading.read_json`).
