### Fixed

- In an environment that stops the agent before grading, a right answer scored 0 with `policy_sandbox_failure` if the agent had left about 1,000 folders in one another in `/dev/shm`, or fewer with long names. It also did if a folder of the agent's there held a file of another user, such as one that your step verifier had written, and sometimes if a service in the sandbox removed a file of its own there just then. Now the agent gets the score that it has earned. Grade such episodes again.
