### Fixed

- `approval.json` no longer holds the folders of your computer that a grader prints, in the common spellings of a path. A grader's own path, for example, went into the texts of `reference_passes`, `empty_fails` and `stub_fails` whole. It is written as `...` now, and files of the gym, such as `repo/x.py`, stay. The report under `~/.deepgym/qa/` keeps the paths. Approvals written before stay valid, but they keep what they hold: if you shared one that shows a folder, delete it and approve again.
