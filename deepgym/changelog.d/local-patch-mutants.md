### Fixed

- `deepgym qa --mutants` and `deepgym build --mode local` decide the mutation check of a repo-patch gym on macOS and Linux without Docker. Its wrong versions run in `sandbox-exec` or `bwrap`, as those of a function gym do. The check was always inconclusive there, so such a gym could pass only with `--mode docker`, `modal` or `e2b`. Now it can pass or fail. Approvals you have stay valid.
- The mutation check says in which mode its broken versions ran, in the QA report and in `approval.json`. For a gym that others will train on or buy, take `--mode docker`, `modal` or `e2b`: a pass in local mode proves less.
