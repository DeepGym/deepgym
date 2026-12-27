### Fixed

- `deepgym build --agent codex` works with Codex from Homebrew and from Codex's own installer. On macOS both ended at once ("sandbox-exec: execvp() of ... failed"), and on Linux the installer's did.
- On Linux, a Codex build works with Codex from bun, yarn and a local `npm install`. No command of the agent started there.
- A build works with Codex from pnpm, and with Codex from npm behind a small script of yours, if that ends with `exec` and the full path of the program. These builds ended with "node: not found".

### Changed

- A build starts the CLI's own program now, not a script of yours that stands in front of it, so options that such a script adds do not reach a build. Before, they did. One that turns Codex's sandbox off let the agent's commands read and change your files. One that turns off Claude Code's permission questions let its file tools read your files, but not change them. If a script of yours adds one of these, look at what your builds did: `~/.deepgym/builds/<id>.jsonl` holds the session of a headless build. A script that does not name its program ends the build with exit code 2.
- Before the session, a build starts the CLI once, the way it will start it for the session, and Codex also runs one command in its sandbox. If that fails, the build ends with exit code 2 and says what to do. Claude Code from npm 12, or from pnpm since version 10, is such a case, unless you let its install script run: `npm install -g @anthropic-ai/claude-code --allow-scripts=@anthropic-ai/claude-code`.
