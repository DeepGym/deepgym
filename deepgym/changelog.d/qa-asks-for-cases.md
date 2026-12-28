### Fixed

- `deepgym check` and the gate of `deepgym build` no longer fail a sound gym because the machine killed its verifier once, as one short of memory does. The line was `FAIL  protocol  verifier output breaks the protocol: Verifier did not produce valid JSON. stdout: ''`, with `exit_code=137` in Docker and `exit_code=-9` on your own machine. That is undecided now, with exit code 2: run it again.
- `deepgym check --mode docker` no longer fails a sound multi-turn gym that needs `deepgym_solution`, such as each that `deepgym new --kind multi-turn` makes. The line was `FAIL  protocol  the verifier broke on every run: ... deepgym_solution is unavailable`. Docker can't run such a gym, so that is undecided now, with exit code 2. Check it with `--mode local` or `--mode e2b`.

### Changed

- `deepgym qa` asks for what `deepgym check` asks for: the reference run reports its `cases`, a dict that the verifier returns says `passed`, and each failed case says why. A gym without them passed QA and could be approved, and then failed `deepgym check`. If a gym of yours fails now, the line says what to add, and then it needs a new approval. Other approvals stay valid.
- A verifier that breaks on every run fails `deepgym qa`, as it fails `deepgym check`. It was undecided.
- The import scripts for HumanEval, MBPP, EvalPlus and BigCodeBench write verifiers that report a case. Run them again: `deepgym qa` fails what they imported before.
