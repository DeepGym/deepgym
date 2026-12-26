### Fixed

- On Linux, `deepgym qa` works during a Codex build. Codex puts an empty `.git` into the workspace while a command runs, and DeepGym refused the gym for it ("holds what looks like Git metadata"), so the agent could not check its gym before the end.
