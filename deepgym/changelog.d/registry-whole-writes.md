### Changed

- The scripts that import a benchmark (`scripts/import_*.py`) need DeepGym 0.8.17 or later installed, as `pip install -e .` in their clone does.

### Fixed

- `deepgym register`, `deepgym register --remove`, an import of Harbor tasks and the import scripts replace a `registry.json` in one step. Before, a crash or a full disk in the middle left half a file, and a page that loaded at that moment could read one. Now the old file stays, with the links of its gyms, and the command can be run again. A `registry.json` that is a link stays one, and a file keeps its mode.
- `deepgym register` keeps the links of gyms that the `registry.json` does not list, as after a damaged one was moved away, and prints the command that lists them again. It deleted them before.
- Several `deepgym register`, `deepgym register --remove` and imports of Harbor tasks at once are fine: each waits until the one before it is done. Before, two at the same moment could leave a gym out of the list or damage the file.
- When the server stops, an open Overview says so in one line. It said that the run totals did not load, beside those totals.
- A `.DS_Store`, which a Mac leaves in a folder it has shown, no longer makes `deepgym register` say that the folder holds another benchmark.
- A QA report, an approval or a build record that does not fit on the disk leaves no temporary file behind.
