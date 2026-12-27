### Changed

- A Codex agent downloads no plugins when it starts. In a sandbox with the internet, Codex took about 100 MB of OpenAI's plugins from GitHub into the agent's home on every run. `AGENTS.md`, skills and the MCP servers of an image load as before. A plugin that your image turns on in `/etc/codex/config.toml` does not. Put its skills into `.agents/skills` in the work folder, and its MCP servers into that file.

### Fixed

- `cli_install_command()` installs Claude Code with npm 12 too, npm's current release. npm 12 runs a package's install script only when told to, and without its script `claude` ends with "native binary not installed". The command now has `--allow-scripts=@anthropic-ai/claude-code`. An image whose `claude` works stays as it is.
