### Fixed

- Does DeepGym run in a container that gives `bubblewrap` no `/proc` of its own? Then local mode and `deepgym build` say so before they start. Until now each run ended without a verdict there, and every command of the agent that builds failed. The [guide](docs/sandboxes.md#local-runs-on-linux) says how to start such a container.
