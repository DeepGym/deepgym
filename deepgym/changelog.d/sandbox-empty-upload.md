### Fixed

- Docker and Apple container sandboxes write empty content without sending it as input. An empty upload went through an `exec --interactive` given no input, which on Docker sometimes never saw the end of it and timed out after 120 seconds. A session's final verifier always gets the agent's reply as a file, empty when the agent gave none, so on Docker an episode in which the agent acted could be graded 0 (`policy_sandbox_failure`) before its verifier ran. The empty solution `deepgym qa` runs on a Harbor task timed out the same way.
