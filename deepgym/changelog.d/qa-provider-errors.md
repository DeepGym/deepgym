### Changed

- Approve your gyms again. The QA rules version went from 8 to 9, so `deepgym check` fails each older `approval.json` until you delete it and run `deepgym qa FOLDER --approve --by NAME` again.
- If a check stays inconclusive, run `deepgym qa` again, a Harbor task with `--mode e2b` and a computer-use gym with `--mode daytona`. If the same reason comes back every time, look at what the gym's own answer does to its sandbox, or raise the gym's time limit.
- In `deepgym qa`, a control fails when every run of it ends in the verifier's own error (`runtime_error`, `import_error` or `invalid_score`) although every run of the reference was judged: the environment works, so the break is the gym's.
- A verifier that runs out of time before it reads the agent's work is named `timeout`, not `verifier_error`. So is a Harbor task whose `tests/test.sh` does not start within 60 seconds. Such a run has no verdict, as before.
- A verifier that is killed after it read the answer is still a judged 0 (`solution_error`). `metrics['verifier_exit_code']` now holds its exit code.
- When DeepGym can't read the reward of a Harbor run, or nothing comes back, `metrics['failure_phase']` is `reward` and `metrics['failure_kind']` names the cause. The run is still a judged 0 with `policy_sandbox_failure`.
- The checks of `deepgym qa` and `deepgym check` say in plain words why a run got no verdict. `mutants_killed` names each mutant that got none, and its error, where it gave only their number.

### Fixed

- In `deepgym qa`, `policy_sandbox_failure`, `desktop_action_failure` and `capture_provider_failure` count neither for a gym nor against it, since a sandbox provider can cause them too. The check is inconclusive and names the error. Such a reference failed the gym, and checks that ask for a low score, such as `empty_fails`, `busy_fails` and `must_fail` controls, passed on it.
- In `deepgym qa`, a timeout or a killed verifier no longer fails the reference or a `must_pass` control, since a slow machine or one short of memory causes both. This covers a run that ends with `solution_timeout`, and one whose verifier was killed after it read the answer. `must_fail` controls and mutants may hang, so there each stays a judged 0.
- The verifiers that `deepgym new` writes now name a call past its time limit `solution_timeout`. Those for a function, a repo patch and a multi-turn gym said `solution_error`, which still fails the reference.
- A gym written before needs the same three lines in its `verifier.py`: in the import (a repo patch adds the name to its own), in `run_case` and in `result`. Give each the indentation of the line it replaces; the multi-turn import stands under `try:`. Paste them before you approve the gym again, since any change to `verifier.py` voids its approval.

  ```python
  from deepgym_solution import LaunchError, SolutionTimeoutError, load_solution
  'error_type': 'solution_timeout' if isinstance(exc, SolutionTimeoutError) else 'solution_error',
  'error_type': 'solution_error' if problem else next((c['error_type'] for c in cases if 'error_type' in c), None),
  ```
- Three kinds of run still count: one that earned reward, whatever its error, a Harbor run whose `tests/test.sh` came to an end of its own and left no usable reward, and a model's answer in the `--model` probe.
- `deepgym qa` and `deepgym check` fail a gym when a run of its reference is judged below 1.0, or two judged runs of it score differently, and another run of it got no verdict. They said inconclusive.
- `deepgym check` says inconclusive, exit 2, when its runs got no verdict, for example because the sandbox could not start. A verifier that raises on every run still fails, exit 1, and the `protocol` check names the error.
