### Fixed

- An audit no longer calls a verifier robust when its attacks lost their sandbox. An attack that earned nothing and ended with `policy_sandbox_failure`, `desktop_action_failure` or `capture_provider_failure` gets no verdict, as in `deepgym qa`, so the audit is inconclusive and is not stored. This concerns the audit API, `RewardAuditor` and the exploit scans on a sandbox provider.
- An audit result stored by an earlier version may rest on such a run. Audit the verifier again to replace it.
