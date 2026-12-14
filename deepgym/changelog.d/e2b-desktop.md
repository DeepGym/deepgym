### Added

- Linux desktop sessions now run on E2B with `DeepGym(mode='e2b')` and the new `deepgym[e2b-desktop]` extra, which adds the E2B desktop SDK to `deepgym[e2b]`. The default template is `desktop`. Set `image` to use a custom E2B template. The agent's own user runs that desktop, so a click, key, type or screenshot that fails or doesn't finish in time once the agent's first action is sent is its judged 0 (`desktop_action_failure`), as on every desktop.
