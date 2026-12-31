### Fixed

- **In a session, a command that is stopped at `timeout_per_step` gives back what it had printed.** Until now the agent got only `[timed out after 30s]`, and could not see how far its tests had come. If that is more than 100,000 characters, as from a loop without an end, it gets the first and the last 50,000, cut between lines, and a word on how many are left out. A line `DONE` in it does not end the episode: a build may print one before it starts a server.
