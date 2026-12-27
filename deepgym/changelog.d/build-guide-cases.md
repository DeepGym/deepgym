### Changed

- The guide for the agent asks for cases next to the change: what the old code got right there, and inputs that only a check a little too loose lets through. A hasty fix that breaks one of them earns nothing.
- The guide also says that the reference holds only the part of a fix that changes behavior, and that `SOURCE.md`, which goes along with the gym, names no folder of your computer.
- In a `repo-patch` gym, a patch that adds a file, such as a new test, earns 0, as before. The guide now has the agent say so in the task, and the example of `deepgym new` says it.
- `deepgym new`, `check` and `qa` name `DEEPGYM_BUILD_CHANNEL` where they act as in a build, which sets it. If it is left in a shell of yours, unset it.
- A file that `prompt_files` lists and the gym does not have is called missing, as one of `support_files` is.
