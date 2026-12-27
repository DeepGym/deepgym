### Fixed

- When the agent's CLI ends a headless `deepgym build` with an error, the build gives the reason that the CLI names, such as a refused login or a reached limit. It gave only the exit code.
- If the build had a copy of this machine's Claude Code login, the error also says that a build cannot renew it. When Claude Code renews that login while a build runs, the build ends.
