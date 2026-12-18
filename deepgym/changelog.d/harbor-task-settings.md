### Fixed

- A task.toml key Harbor doesn't know is no longer ignored without a word. DeepGym still loads the task as Harbor does, and `deepgym harbor import`, `deepgym run` and `deepgym screen` now name each such key in the top level, `[environment]`, `[agent]`, `[verifier]`, `[verifier.environment]` and the artifact tables, with the closest known key when one is close (`agent.netwrok_mode: did you mean network_mode?`).
- A Harbor task whose `[agent]` and `[verifier]` timeouts add up to E2B's or Modal's sandbox lifetime, 24 hours, is refused before any sandbox is created, with no verdict, both numbers and the fix: lower `[agent] timeout_sec`. Its sandbox could otherwise be retired before grading.

### Changed

- `deepgym harbor import` prints under each valid task the network and the timeout of its agent and its verifier, each marked `set` or `default`, and warns when the task sets no agent network: the agent then gets public internet on E2B and Modal outside strict mode, Harbor's default. `deepgym run` and `deepgym screen` print the same lines before they start.
- The screen report's header is `schema_version` 4. It adds `sandbox_lifetime_s`, the lifetime the Harbor timeouts were checked against, and `harbor_settings`, each Harbor task's settings.
- The Harbor docs say how `reward.json` becomes the score and the reward components.
