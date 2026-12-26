### Fixed

- An approval made without `--mutants` says that the mutation check did not run. `deepgym qa` says so under the result and when it approves, and `deepgym check`, the DeepGym UI and the `manifest.json` of `deepgym harbor export` name `mutants_killed` among the checks that did not run. This holds for the approvals you have, too. They stay valid, since the QA rules version stays 9.
- Where `deepgym check` suggests the command that approves a gym, it says when to add `--mutants`.
