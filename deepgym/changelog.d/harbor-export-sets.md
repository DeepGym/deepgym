### Added

- `deepgym harbor export` takes a registered set, such as `oss_python_fixes` or a `deepgym register --as` name, for every environment in it, and `--taskset ID` for the environments of a DeepGym UI task set. It writes a `manifest.json` beside the task folders that lists each task with the environment it came from, the deepgym version that exported it, the environment's fingerprint and the QA checks of its approval. An environment that does not export is named with the reason on stderr, the others are still written, and the command exits 1. `docs/environments/run-in-harbor.md` covers running the folder with any Harbor agent.

### Changed

- `deepgym screen` now accepts the same set names as `deepgym harbor export`. A name matches the environments registered under it as a benchmark first, such as a `deepgym register --as` name, and otherwise those whose names start with it and a slash, such as `oss_python_fixes`; both in any case. `deepgym screen oss_python_fixes` used to fail with `task.md not found`.

### Fixed

- A Harbor export of an environment whose reference answer is a unified diff or a jq filter asked the agent for a Python module at `/app/solution.py`, against what the task text asks for. It now asks for a diff at `/app/solution.diff` or a jq filter at `/app/solution.jq` (as it does for a jq environment without a reference answer), and grades that file.
- A Harbor export of a jq environment now installs jq in its image when the image lacks it, and its image fails to build when its jq is older than 1.7, which the verifier requires. The default image has none, so on a Harbor environment that adds nothing to the image the grade failed on every answer, the reference included.
- The grade log of a Harbor export could end with a `Killed` line from bash, which reads as a failure, when the command in `tests/test.sh` that ends the solver's processes was killed itself. It no longer does.
