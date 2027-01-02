### Fixed

- **With the host relay, a Claude Code or Codex run that fills the sandbox's disk goes on.** Each model call passes through files in the sandbox, so such a run could end as an error at its next call, a 0. Now responses go through a small memory file system there, and requests too once the disk is full. It takes at most a tenth of the sandbox's memory.
