### Fixed

- A Claude Code build from an HTTP(S) source can fetch it with `curl -fsSL --proto -all,http,https -- URL`, the form the builder now names and allows. Claude Code refused the old `--proto =http,https` form.
- A Claude Code build may run `deepgym --help` and `deepgym qa --help` without asking.
- The build prompt names the source's scheme in lowercase, and its host and port as written, as the only address the agent can reach.
- The build prompt tells Claude Code that no rule lets a command run mkdir, rm, mv or cp, to make and change files with the file tools and keep them in the workspace, and, for an HTTP(S) source, to write a URL unquoted and save a download with `> FILE`.
