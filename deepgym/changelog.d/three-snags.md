### Fixed

- The example `cli_task` says that git is missing where its answers run, as in `python:3.12-slim`, and gives no score. A right answer scored 0 there.
- A gym that was built with an image of yours names it even if the build ends before its gate, as with two gyms or a `.git` folder in one. The `deepgym qa` command that such a build prints failed, since the gym's packages were missing.
- `deepgym check` and `deepgym qa` say in one message that a verifier returns neither `cases` nor `passed`. You learned of `passed` only once `cases` was there.
