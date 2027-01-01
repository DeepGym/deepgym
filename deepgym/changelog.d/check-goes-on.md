### Changed

- **In a build, `deepgym qa` says what to do if the agent's CLI stops it.** It says so before the check starts, and the agent's guide says the same: the check goes on, and the same command gets its result as long as the gym and `SOURCE.md` are as they were. The result stays until it is read, even if another `deepgym qa` ends with an error in between.
