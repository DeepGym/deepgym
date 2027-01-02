### Fixed

- **In a Harbor task on E2B, Claude Code and Codex can run commands that start very many processes, such as a large test suite.** From 0.8.8 to 0.8.34, a process that had ended could stay in the sandbox's process table until the whole run was over. Once there were very many of them (about 15,700 in a sandbox with 4 GB) the agent's commands failed, with `No space left on device` or `Resource temporarily unavailable`. In strict mode, and in environments of your own on E2B, such commands can still fail.
