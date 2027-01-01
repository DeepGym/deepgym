### Fixed

- **A headless build with Claude Code no longer tells you to press Ctrl-C while it waits for a command.** If the agent is done and a command of its own still runs in the background, such as a long `deepgym qa`, the build waits for that command. In a terminal, Claude Code then said `ctrl+c to exit now`, and that would have ended the whole build. `deepgym qa --second-ai` showed the same line. Everything else that Claude Code prints there still comes at once.
