### Changed

- In an environment that stops the agent before grading (`stop_agent_before_grading`, which `as_session_env` sets), each agent shell command in a sandbox runs with at most `deepgym.session.AGENT_TASKS` (512) processes and threads of the agent's user at once. On E2B's default sandbox a fork bomb was held there, short of every task the sandbox allows. That was measured on E2B only: the local backend sets no limit, a Docker sandbox's own limit of 512 processes in all still lets a fork bomb take every task (the episode is still a judged 0), and gVisor, which Modal runs, shows no check of this limit in its source (not run). The stop also removes what the agent left in shared memory: its files in `/dev/shm` and its System V shared memory, message queues and semaphores.
- A Windows environment now refuses `stop_agent_before_grading` when it is built, not when the episode is graded.

### Fixed

- In a session, a final verifier that can't be put in place or started because the agent left the sandbox with no free space or inodes is now the agent's judged 0 (`policy_sandbox_failure`), not a missing verdict. So is a run whose temporary folder can't be made on a full disk, which used to report no usable temporary folder instead of `sandbox_full`.
