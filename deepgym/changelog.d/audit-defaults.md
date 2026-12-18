### Changed

- `deepgym audit` makes no model call by default, even with an Anthropic key set. It runs every attack but `llm_attack`, which asks a model to write exploits; name `llm_attack` in `--strategies` to run it. Before, a plain audit asked the model when a key was set, and without one reported a good verifier `INCONCLUSIVE`. The audit API, `AdversarialTester` and `RewardAuditor` have the same default.
- `deepgym audit` exits 1 when an attack gets through (`EXPLOITABLE`) and 2 when none did but some got no verdict (`INCONCLUSIVE`), as `deepgym qa` does. It exits 0 only for `ROBUST`. Before, it exited 0 in each case.

### Fixed

- The audit's risk rating counts what each attack that got through earned. An attack that gets full marks rates `HIGH`, where it could rate `MEDIUM` before.
- The audit's header names the verifier by its own hash, `verifier_hash` in `--json`, instead of the task's id, which two verifiers for one task shared.
- The audit lists each attack it ran with its score, and shows patterns and advice from a text search of the verifier only when an attack got through.
