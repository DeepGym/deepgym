### Fixed

- **In a build, the agent gets the result of its own `deepgym qa` even if that takes longer than its CLI lets a command run.** The check goes on when the CLI ends the command. If the agent runs `deepgym qa` again and the gym has not changed, it gets the result of that check, and no new one starts. If it asks twice at the same time, one check answers both.
