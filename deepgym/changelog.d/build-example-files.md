### Changed

- In a build, `deepgym new` leaves out the example's own code and controls, such as `repo/amounts.py` and `controls/must_zero/input_length.diff` of a `repo-patch` gym. A headless Claude Code can overwrite a file but not delete it, so most finished gyms still held them. It also names the command that a build lets the agent run, and no longer `deepgym check`, which a build refuses. Outside a build nothing changes.
- When a file or folder that `support_files` lists is missing, the error says so and what to do. It said that it is "not a file under" the gym's folder.
