### Fixed

- `--mode docker` works on a machine with one CPU. DeepGym asked Docker for two CPUs per sandbox, and Docker started none.
