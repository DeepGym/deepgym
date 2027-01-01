### Added

- **A build gives the agent the Node of your machine, with the `npm`, `npx` and `corepack` that came with it.** So it can run the tests of a project in JavaScript, with Claude Code and with Codex. It is the Node that `node` starts in the folder where you start the build, also with nvm, fnm, mise or volta. Install the project's packages before the build, as it reaches no npm registry. A [second AI](https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/authoring/second-ai.md) gets it too. [A project in JavaScript](https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/authoring/build-with-an-agent.md#a-project-in-javascript).

### Fixed

- With mise or volta, a build with a Codex from npm no longer needs the folder of the real `node` on your `PATH`.
