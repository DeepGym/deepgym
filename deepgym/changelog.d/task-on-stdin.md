### Fixed

- **Claude Code and Codex start with a task of 128 KiB or more.** From 0.6.0 to 0.8.34 such a run got a 0 before the CLI had started, for Linux starts no program with an argument that long. To find one, look for `CLI supervision failed: [Errno 7] Argument list too long` in its output, and run it again. Now the CLI reads the task from its stdin.
- **An agent that ends processes by a word of its task no longer ends its own CLI.** If the task named `server.py`, a command such as `pkill -f server.py` also matched the CLI, as the task stood in its command line. That ended the run there, and the work was graded as it was then. In strict mode the CLI went on. A command that ends the CLI by its own name still ends the run.
