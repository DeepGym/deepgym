### Changed

- **Local runs need less CPU time than with 0.8.23,** so a machine grades more answers in the same time. On Linux with 8 CPUs it was about a quarter less if the verifier calls `load_solution`, and about a tenth less if it calls `run_solution` for each of 8 cases. A run alone ended sooner too: after 0.13 instead of 0.18 seconds with `load_solution`. On a Mac it was about a tenth less CPU time with `load_solution`.

### Fixed

- In local mode on Linux, the verifier now waits until everything that an answer started is over. On a busy machine it could continue a few milliseconds too early.
