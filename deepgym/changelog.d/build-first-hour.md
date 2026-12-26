### Changed

- In a terminal, Claude Code runs the commands of `deepgym build` without asking. They run in the build's sandbox: they read only the workspace, the source and the programs they run on, write only in the workspace, and reach no host but the source's. A command that asks to leave the sandbox runs inside it. Headless builds keep their list of commands.
- A function or script gym that is built from a Git repository has to ship the code before the fix, as `controls/must_fail/before_fix.py`, or a comment there that says why there is none. Without the file the gate is inconclusive.
- `deepgym qa` grades that file too, in every gym with a `reference_solution.py`: the code before a fix has to earn zero, where other `must_fail` controls may earn part of the credit. If it ends in an error in every case, the gym is inconclusive.
- In a terminal, `deepgym build` waits for Enter before it starts Claude Code, so that you can read what comes. Ctrl-C there leaves no folder behind.
- `deepgym build` ends with two lines: the verdict with its reason, and the command that comes next. If the agent left no gym, it says so, and a headless build repeats what the agent said last.
- `deepgym check` in a build points the agent to `deepgym qa`, which runs every check there.
- A build with Claude Code needs release 2.1.352 or a later 2.x. An older one is refused with the way to update it.
- `deepgym build` exits with 2 when the agent's CLI is missing or signed out. It was 1.

### Fixed

- `deepgym build` makes sure that the gate can run before it starts the agent. When Docker is not running, a cloud sandbox does not start, or Claude Code's sandbox lacks a program on Linux, it says so with the other modes to choose from, and exits with 2. Before, this showed only after the session.
- A build in the terminal says how long builds took us, what Claude Code asks first and what to choose, what runs without asking, and that the gate starts once you type `/exit`.
- When you close the terminal of a build, it stops Claude Code and removes its temporary folders. Before, a copy of the source's Git history stayed behind.
- An agent that starts a second gym can set the first one aside with a `SET_ASIDE.md` in its folder. The build then checks the other one and names the reason. Before, two gyms ended the build.
- Claude Code no longer updates itself during a build, and it registers no handler for its links with your system.
- On macOS the commands of a build write no more in the temporary folder that all Claude Code sessions share.
- On Linux, the commands of a Claude Code build are confined as they are on macOS and as the documentation says. From 0.8.7 to 0.8.18 they were not: in a terminal, a command that you approved could read and change the files of your user, all but the logins that the guide names, such as `~/.ssh` and `~/.aws`. A headless build ran only a short list of commands, which in a terminal ran without a question too.
