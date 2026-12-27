### Added

- `deepgym new NAME --kind repo-patch --from COMMIT --files PATH ...` copies files and folders of a Git repository into the gym, byte for byte, as they were at that commit. An agent of a build uses it too. Until now it typed the code out, and often cut it down. A repository that another user owns is read once you allow it with `git config --global --add safe.directory FOLDER`, as in `deepgym build`.
- The gate of a build has the line `source_files`. It says how many files under `repo/` are those of the commit before the fix, byte for byte, and names the others.
