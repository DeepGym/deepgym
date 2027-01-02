### Fixed

- **At E2B, a final verifier that fails for lack of disk space is a 0 (`policy_sandbox_failure`)** if the disk had room after the setup, was full when grading began, and the agent acted in between, as the reward contract says. The result says that the disk was full and how much was left. Right work gets this 0 too if the verifier needs more room than that. Nothing changes in local mode, in containers and with other providers.
- If the agent left `/tmp` full, a session's verifier that prints to stderr can still give its grade, as long as the sandbox has 1 MB left on another disk or in `/dev/shm`. Before, such a run could end without a verdict.
