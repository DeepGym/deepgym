### Fixed

- **A CLI supervisor status whose exit code is JSON `true` or `false`, or that has no `stop_reason`, is malformed too.** It now fails a Claude Code or Codex run as `CLI supervision failed: its status is malformed`, a scored supervision failure, where the exit code was read as 1 or 0 and a missing `stop_reason` raised `KeyError` from the agent's run.
- **Half a character in a CLI supervisor status reads as U+FFFD, as it does in the CLI's events.** A status whose error, CLI version or version error held one (the escape `\ud800`, say) made a traced run raise as it wrote the trace, which `deepgym screen` counted as a setup error with no verdict. The run now ends as its status says.
