### Fixed

- In a build with Claude Code, its `Read`, `Grep` and `Glob` tools open no folder whose path differs from the source's only in letter case, such as `~/project` beside `~/Project` on Linux. The agent then reads the source with commands.
