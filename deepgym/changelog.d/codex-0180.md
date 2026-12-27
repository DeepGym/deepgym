### Changed

- Codex agents run on Codex 0.180.0 (from 0.177.4). Rebuild the sandbox images and E2B templates that you run Codex in. In an image, run `npm install -g --prefix /usr/local @openai/codex@0.180.0`. For E2B, build a template under a new NAME with `python deepgym/scripts/build_e2b_cli_template.py NAME` from a clone of the DeepGym repository, and put NAME into the environment's `image`. A sandbox with a Codex other than 0.180.0 or a later 0.180 release is refused, with the npm command in the error: the run ends with no verdict on the agent's first action, and is graded 0 after an earlier step. Images for Claude Code stay as they are, and a Harbor task's E2B template is rebuilt by itself.
- A Codex agent has the same turns, and `max_turns` stops it at the same one, as with 0.177.4, though Codex prints more items now, such as one around each command. Codex's own notices, such as falling back from WebSockets, are no turns any more.
- Codex 0.180.0 asks an OpenAI host for switches (Statsig) when it starts. DeepGym turns that off for runs and builds. A build still gets its model list, with the instructions for each model, from OpenAI.
- A Codex build has no web search, as a Claude Code build has none. A search runs at OpenAI, outside the build's sandbox.

### Fixed

- A Codex run on a ChatGPT plan that is used up, out of credits or at its spend cap ends with no verdict (`provider_error`), as a run on an API account without quota does. It was graded as the agent's own failure. If you run Codex agents on such a plan, run those again whose error starts with "You’ve hit your usage limit", "Your workspace is out of credits" or "You hit your spend cap".
- The page of a build with Codex 0.178.0 or later shows no lines of raw JSON around each command. A notice of Codex and the start of a helper agent are one short line each, and an event that DeepGym does not know is named, with its JSON behind a fold.
- On the page of a Claude Code build, a call that Claude Code refused says why in its own row. A line of raw JSON said it again below the call.
