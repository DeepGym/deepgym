### Fixed

- `deepgym compare` and the compare page of the UI compare two runs of a gym also if somebody wrote another `difficulty` into its `metadata.json` in between, as `deepgym screen` advises. It counted as another gym, so nothing was compared. Runs that you already have can be compared too, on the machine where the gym is, if nothing else was changed in it since.
- An environment that states no difficulty is `unmeasured` in Python and in the API too, as in `load_environment(...).difficulty`. It was `medium`, and `deepgym create` wrote that word in. No hash of an environment changes with that.
- A Harbor task has the difficulty that its `task.toml` states under `[metadata]`, if that is `easy`, `medium` or `hard`. It was shown as `unmeasured`. Import a set again to see it in the UI. From then on, the set's tasks are also in the suite of that name.
