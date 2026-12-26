### Fixed

- On Linux, a Codex build reads the copy of the source's Git history that its prompt names. From 0.8.9 to 0.8.18 the copy was in `/tmp`, which such a build keeps from its commands, so Git answered "not a git repository", and an agent that kept to its prompt found no history. The copy is in the build's own folder now, on every system.
