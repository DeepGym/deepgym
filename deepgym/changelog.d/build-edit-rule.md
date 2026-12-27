### Fixed

- A build with Claude Code writes in its whole workspace after a command changed the folder, such as `cd envs/my_gym`. In a terminal it asked you first, and a headless build was refused. That is still so for a few workspaces, such as one with a `?` in its path.
