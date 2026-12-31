### Fixed

- **In a build with Claude Code, the files that DeepGym closes to the agent are closed to its `Read`, `Grep` and `Glob` tools too, not only to its commands.** On a Mac that holds however you type the source's folder. [Which files these are](https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/authoring/build-with-an-agent.md#what-commands-can-read).
- On a Mac, Claude Code's `Read`, `Grep` and `Glob` also read a source with an accent or Korean letters in its path.
