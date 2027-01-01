### Changed

- **In a build, `deepgym qa` says what to do if the agent's CLI stops it.** It says so before the check starts, and the agent's guide says the same: the check goes on, and the same command gets its result if the agent runs it again before it changes anything. The result stays until it is read, even if another `deepgym qa` ends with an error in between.
