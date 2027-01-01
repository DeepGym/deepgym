### Fixed

- **A run with `--mode local` no longer depends on the terminal that it was started from.** A verifier and an agent's commands have an empty stdin there, as in a container, even if DeepGym was started with its standard files closed.
