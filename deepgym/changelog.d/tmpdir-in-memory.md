### Fixed

- **If you graded in local mode on Linux with `TMPDIR` in `/dev/shm`, grade again.** From 0.6.1 to 0.8.23 every answer scored 0 there, right ones too, if the verifier starts it as a script, with `run_solution`. If the verifier loads the answer, with `load_solution`, the run had no verdict. Now both are graded as in any other folder. macOS, Docker and the sandbox providers were not affected.
  - **To see whether this is your case,** run `python -c "import os, tempfile; print(os.path.realpath(tempfile.gettempdir()))"` where your job runs. If it is, that prints a path in `/dev/shm`.
  - **The scores to grade again** are those of runs in which every answer scored 0. Some verifiers also say `can't open file '/dev/shm/...`, such as each from `deepgym new --kind script`.
