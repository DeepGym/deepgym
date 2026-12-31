### Fixed

- **On a full E2B account, runs wait for a free place.** E2B runs only so many sandboxes at once, 10 on a free account and 100 or more on a Pro one, and lets you start only a few a second. DeepGym often asks for more: its rewards for TRL and OpenRLHF start up to 32 at once. Until now each run that E2B refused ended without a score: `E2B failed: 429: Rate limit exceeded, please try again later.` Now `dg.run`, `dg.run_batch`, `dg.eval`, `dg.run_episode`, the rewards and tools for trainers, `deepgym qa` and `deepgym screen` wait for a place, and a warning says once that the account is full. The wait takes nothing from the agent's time or a verifier's. A run still ends with that error if this process has none open and no place gets free for 10 minutes. A session that your own code opens with `dg.session` or `dg.trace` still gets E2B's refusal at once, and so does a run while such a session is open. The error now says how to play more episodes than the account has places: call `dg.run_episode` in the threads of a pool.

### Changed

- If the grader of a Harbor run with Claude Code or Codex has to wait for a place at E2B, DeepGym deletes the agent's sandbox first. If your own code then calls `score()` once more on such a session, it gets a `SessionClosedError`.
- On a free E2B account, the warning that a sandbox can run for one hour at most no longer comes with every sandbox.
