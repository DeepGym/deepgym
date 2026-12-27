### Changed

- The gate of `deepgym build` refuses what `deepgym check` refuses: a missing file, a key in `metadata.json` that DeepGym does not know, a verifier that does not parse, or a failed case without a reason. Before, a gym could pass the gate and fail `deepgym check`.
- A build says which model writes the gym. Headless, it prints the one that Claude Code names. In a terminal, its first note says where Claude Code shows it.
- A build says before it starts that twenty-one builds took us 8 to 41 minutes, 20 of them under half an hour. It said 10 to 16 minutes, from five builds.
- The guide for the agent says that the task keeps the request's own words and adds what the grader checks and they leave out, but never which line is wrong or why. It names `prompt_files`, which adds the text of source files to the task of a single-turn gym.

### Fixed

- `deepgym check` accepts `allowed_actions`, `tools` and `root_tool_settle` in the `metadata.json` of a multi-turn gym. It refused them, though the gym loads with them.
- When `HOME` is not your own home folder and Claude Code's login is not found, the message says that this is why. It advised to log in, which does not help.
