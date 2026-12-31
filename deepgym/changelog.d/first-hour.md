### Changed

- **[Start here](https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/start.md) has a way for records, rules and past decisions.** It says what to put into the folder, that one build makes one task and not one for each decision, and how to say which task you want: with one sentence after `--request`. The page [Build a gym with Claude Code or Codex](https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/authoring/build-with-an-agent.md) says so near its top too, and shows its first command without Docker as well. For records without a request the agent writes one itself, and says so in `SOURCE.md`.

### Fixed

- **`deepgym settle` names the next commands with the `--mode` that your gym was built with.** The command for a repair left it out. So after a build with `--mode local --unsafe-local-qa` it stopped if Docker wasn't running. The `deepgym qa` above it left it out too, and so did the one with `--approve` that `deepgym check` names: both ran the agent's grader on your own machine, also after a build in Docker or a cloud sandbox.
- If the output file of `deepgym screen` is there already, the error now names the option for another one: `--out`, or `--keep` for the list of tasks.
