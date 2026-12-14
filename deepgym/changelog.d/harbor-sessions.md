### Added

- Imported Harbor tasks on E2B now accept a CLI agent in `DeepGym.run_episode`, console jobs and `deepgym screen`. Harbor CLI jobs in the console and screen require the host relay.

### Changed

- In 0.8.7 the host relay did not check offline requests. All offline relay sessions, including non-Harbor sessions, now receive HTTP 403 for remote URL fields and unsupported provider tools, including MCP, web fetch, hosted shells and code interpreters. Web search requires the environment's opt-in. The relay skips model-written tool arguments and parameter schemas. If the CLI stops on this refusal, the session ends with no verdict.
- **Before upgrading from 0.8.7**, check where you run `dg.run(harbor_task, script)`. On E2B and Modal, Bash used to run as the unprivileged `dgagent`, offline unless the task set `[environment].allow_internet = true` and the host set `DEEPGYM_HARBOR_AGENT_INTERNET=1`. The new default uses `[agent].user`, then the image's `USER`, then root. It follows the task's internet policy and no longer reads `DEEPGYM_HARBOR_AGENT_INTERNET`, so the agent is online unless the task sets `allow_internet = false` or a restricted `network_mode`. It uses the VM process context. An online agent can fetch public solutions. A root agent can change programs the grader runs.
- For training, use [E2B strict mode](https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/environments/sessions.md#strict-mode) to restore the old account and offline network. Modal requires a prebuilt registry image and has no offline, unprivileged Bash mode. Its shared work-directory transfer can score a correct answer 0 if the tests depend on other files or services.
- On E2B, processes the agent starts in the default mode can now keep running while a task with no declared output paths is graded, as in Harbor. 0.8.7 stopped them first. Strict mode still stops them, so use it for training on public tasks.
- A raw E2B `TimeoutException` now counts as a transport failure with no verdict. In 0.8.7 it scored zero. Watch your masked rate after upgrading. A confirmed stopped sandbox after an action still scores zero.
- Harbor failure metrics include `failure_phase` for the operation that failed and `failure_kind` for the underlying exception or provider HTTP status.
