### Fixed

- **On E2B, all but one of several processes that started at once with the same new image ended with an error.** E2B ends the build of a template when somebody asks for a newer one of the same name. Now these processes wait for the newest build and use it, also if the process that asked for it is gone. If that build fails, each of them builds once itself. Such a run had no grade, never a wrong one. This needs the `e2b` package 2.65 or newer, so update an older one before you start several processes: `pip install -U e2b`.
