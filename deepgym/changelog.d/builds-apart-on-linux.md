### Changed

- **On Linux a build no longer starts from a folder that holds the folder of all builds**, as your home folder holds `~/.deepgym/builds`. Build from the folder of your project, or give the builds another folder: `DEEPGYM_BUILDS_DIR=/some/other/folder deepgym build ...`. In an image whose home folder lies inside Python's own folder or a system folder, such as `/usr/src/app`, every build needs the variable.
- `deepgym build` no longer takes the folder of all builds, or that of one build in it, as a source.

### Fixed

- A command of a Codex build on Linux could stop with "failed to enumerate unreadable glob paths".
