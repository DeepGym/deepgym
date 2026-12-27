### Changed

- A build whose session ends without a gym to check, for example because a package is missing, has the status `agent_stopped`. The app and the terminal give the agent's reason, and the terminal says what comes next. Before, they said "agent crashed" and "Error". `agent_crashed` is left for a command that failed.
