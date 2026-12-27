### Added

- `deepgym build ./repo --agent claude --request issue.md` gives the agent the words of an issue, from a file or as text. The agent looks for the fix of that issue, and the task keeps its words. Without `--request` the agent chooses a fix itself, and has to write the request if the history holds none.
