### Added

- **On E2B a warning says when a Dockerfile loses the folder of its `FROM` image.** E2B's builder doesn't keep that image's `WORKDIR`, such as `/go` of `golang`. If the Dockerfile has no `WORKDIR` line of its own, its `RUN` and `COPY` lines start in `/`, and the agent and the tests in `/home/user` unless `[environment].workdir` is set. The guide had promised the image's folder. The warning names the line to add, such as `WORKDIR /go`, to start where Docker does. Nothing changes until you add it.
