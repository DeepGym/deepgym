### Added

- A judged 0 that a failed step or a failed sandbox led to, not the verifier, names the error in `metrics['failure_kind']`, such as `SandboxDiedError` or `HTTP 502`. Until now only some of them did.
- In verl, look for `sandbox_failure` in `reward_extra_info`: it is 1.0 for such a 0, and the log has the line `DeepGym scored 0 for a failed step or sandbox` with the error. If many rollouts have it, read the errors: your machine may be why. If you mix reward dictionaries of your own with DeepGym's in one batch, add this key to them, as verl takes the keys of the first row.

### Fixed

- In sessions and in verl's tool, an error of DeepGym's own while it prepares a verifier gives no verdict. Before, a step verifier's was a judged 0, and in verl's tool the final verifier's too.
