### Fixed

- **After Ctrl-C in `run_batch`, a program could go on for the whole time limit of its runs.** In local mode the verifiers that were at work ran on, and Python waited for them before the program ended. Ctrl-C now ends them at once, as it does in a single `run`, and the same holds for `eval`. Runs that other threads of your program started go on.
