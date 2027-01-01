### Fixed

- A verifier whose working folder was removed, such as a temporary one, can start programs and run the answer again. Until now a right answer that it loaded there with `load_solution()` or `load_files()` could get a 0.
